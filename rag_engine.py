import os
import re
import pickle
import json
import torch
import numpy as np
import networkx as nx
from collections import defaultdict, Counter
from sentence_transformers import SentenceTransformer
from langdetect import detect
from rank_bm25 import BM25Okapi
from deep_translator import GoogleTranslator
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def clean_ocr_text(text):
    """Remove OCR artifacts and Unicode directional markers"""
    text = text.replace("\u200f", "").replace("\u200e", "").replace("\u202a", "")
    text = text.replace("\u202b", "").replace("\u202c", "").replace("\u202d", "")
    text = text.replace("\u202e", "").replace("\u200b", "").replace("\ufeff", "")
    return text


def normalize_arabic_number(text):
    """Convert various Arabic number formats to standard"""
    eastern_to_western = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    text = text.translate(eastern_to_western)

    def fix_reversed(match):
        num_str = match.group(0)
        digits = "".join(c for c in num_str if c.isdigit())
        return digits if digits else num_str

    text = re.sub(r"[\d\u0660-\u0669\u200f\u200e‎‏]+", fix_reversed, text)
    return text


def extract_article_number_robust(text_snippet):
    patterns_numeric = [
        r"(?:مادة|المادة)\s*(?:رقم)?\s*[:\(]?\s*(\d+)",
        r"Article\s+(\d+)",
        r"مادة\s+(\d+)",
        r"\(\s*المادة\s+(\d+)\s*\)",
    ]

    for pattern in patterns_numeric:
        match = re.search(pattern, text_snippet[:300], re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except:
                pass

    arabic_numbers = {
        "الأولى": 1,
        "الاولى": 1,
        "الثانية": 2,
        "الثانيه": 2,
        "الثالثة": 3,
        "الثالثه": 3,
        "الرابعة": 4,
        "الرابعه": 4,
        "الخامسة": 5,
        "الخامسه": 5,
        "السادسة": 6,
        "السادسه": 6,
        "السابعة": 7,
        "السابعه": 7,
        "الثامنة": 8,
        "الثامنه": 8,
        "التاسعة": 9,
        "التاسعه": 9,
        "العاشرة": 10,
        "العاشره": 10,
    }

    text_lower = text_snippet[:300].lower()
    for word, num in arabic_numbers.items():
        if word in text_lower:
            return num

    return None


def extract_articles_ultimate(text, doc_name):
    articles = []

    patterns = [
        r"(?:مادة|المادة)\s*(?:رقم)?\s*[:\(]?\s*\d+",
        r"Article\s+\d+",
        r"\(\s*(?:مادة|المادة)\s+(?:رقم)?\s*\d+\s*\)",
        r"(?:مادة|المادة)\s+(?:الأولى|الثانية|الثالثة|الرابعة|الخامسة)",
    ]

    best_matches = []
    best_count = 0

    for pattern in patterns:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if len(matches) > best_count:
            best_matches = matches
            best_count = len(matches)

    print(f"  📄 {doc_name}: Found {len(best_matches)} article markers")

    if len(best_matches) >= 5:
        for i, match in enumerate(best_matches):
            start = match.start()
            end = (
                best_matches[i + 1].start() if i + 1 < len(best_matches) else len(text)
            )
            article_text = text[start:end].strip()

            if 50 < len(article_text) < 8000:
                article_num = extract_article_number_robust(article_text)

                articles.append(
                    {
                        "doc_name": doc_name,
                        "article_id": f"{doc_name.replace(' ', '_')}_art_{i+1}",
                        "article_number": article_num if article_num else (i + 1),
                        "has_real_number": article_num is not None,
                        "text": article_text[:2000],
                        "full_text": article_text,
                        "extraction_method": "pattern",
                    }
                )

    if len(articles) < 10:
        print(f"  ⚠️  Only {len(articles)} found - using smart chunking")
        articles = []
        chunk_size = 1500
        overlap = 300

        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i : i + chunk_size]
            if len(chunk) > 200:
                articles.append(
                    {
                        "doc_name": doc_name,
                        "article_id": f"{doc_name.replace(' ', '_')}_chunk_{len(articles)+1}",
                        "article_number": len(articles) + 1,
                        "has_real_number": False,
                        "text": chunk,
                        "full_text": chunk,
                        "extraction_method": "chunking",
                    }
                )

    print(f"  ✅ Extracted {len(articles)} articles")
    return articles


def expand_query(query):
    # Simple dummy expansion for now or similar to notebook
    return query


# ============================================================================
# QUERY ROUTER
# ============================================================================


@dataclass
class RouteResult:
    route_type: str
    target_documents: List[str]
    target_article: Optional[int]
    confidence: float
    reasoning: str


class LegalQueryRouter:
    """Routes queries to correct documents BEFORE search"""

    def __init__(self):
        # Document-specific keywords
        self.document_keywords = {
            "Egyptian Civil Code": {
                "ar": [
                    "مدني",
                    "ملكية",
                    "حيازة",
                    "عقار",
                    "التزام",
                    "تعويض",
                    "ضرر",
                    "حق عيني",
                    "دين",
                    "تملك",
                    "حق الملكية",
                ],
                "en": [
                    "civil",
                    "ownership",
                    "possession",
                    "property",
                    "obligation",
                    "liability",
                    "compensation",
                    "damage",
                    "real right",
                    "debt",
                    "own",
                    "property right",
                ],
            },
            "Labor Law": {
                "ar": [
                    "عمل",
                    "عامل",
                    "موظف",
                    "راتب",
                    "أجر",
                    "إجازة",
                    "عقد عمل",
                    "فصل",
                    "استقالة",
                    "ساعات العمل",
                    "صاحب العمل",
                    "مرض",
                ],
                "en": [
                    "employment",
                    "employee",
                    "worker",
                    "salary",
                    "wage",
                    "leave",
                    "employment contract",
                    "termination",
                    "resignation",
                    "working hours",
                    "employer",
                    "labor",
                    "labour",
                    "sick",
                    "vacation",
                ],
            },
            "Commercial Law": {
                "ar": [
                    "تجاري",
                    "تاجر",
                    "شركة",
                    "بيع تجاري",
                    "سمسار",
                    "مزاد",
                    "إفلاس",
                    "سجل تجاري",
                    "عمل تجاري",
                    "تجارة",
                ],
                "en": [
                    "commercial",
                    "merchant",
                    "trader",
                    "company",
                    "commercial sale",
                    "broker",
                    "auction",
                    "bankruptcy",
                    "commercial register",
                    "trade",
                    "business",
                    "commerce",
                ],
            },
            "State Property Law": {
                "ar": [
                    "أملاك الدولة",
                    "أراضي",
                    "أرض",
                    "تعدي",
                    "استيلاء",
                    "ملك عام",
                    "ملك خاص للدولة",
                    "عقوبة على الأرض",
                    "أملاك",
                    "غرامة أرض",
                ],
                "en": [
                    "state property",
                    "land",
                    "lands",
                    "public property",
                    "state-owned",
                    "encroachment",
                    "seizure",
                    "land penalty",
                    "government property",
                    "land fine",
                ],
            },
            "CBE Law": {
                "ar": ["بنك مركزي", "نقد", "عملة", "مصرف", "بنكي", "ائتمان", "مصرفي"],
                "en": [
                    "central bank",
                    "currency",
                    "monetary",
                    "banking supervision",
                    "credit",
                    "cbe",
                    "bank regulation",
                    "financial",
                ],
            },
        }

        self.article_patterns = [
            r"(?:article|مادة)\s*(\d+)",
            r"(?:art\.?|م\.?)\s*(\d+)",
            r"(?:المادة|Article)\s*(?:رقم\s*)?(\d+)",
        ]

    def detect_language(self, query: str) -> str:
        arabic_chars = len(re.findall(r"[\u0600-\u06FF]", query))
        total_chars = len(re.findall(r"[a-zA-Z\u0600-\u06FF]", query))
        return "ar" if (arabic_chars / max(total_chars, 1)) > 0.3 else "en"

    def extract_article_number(self, query: str) -> Optional[int]:
        for pattern in self.article_patterns:
            match = re.search(pattern, query.lower(), re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None

    def score_document_relevance(self, query: str, lang: str) -> Dict[str, float]:
        query_lower = query.lower()
        scores = {}

        for doc_name, keywords in self.document_keywords.items():
            score = 0.0
            matched = []
            for keyword in keywords[lang]:
                if keyword.lower() in query_lower:
                    weight = len(keyword.split())
                    score += weight
                    matched.append(keyword)
            scores[doc_name] = score
            match_msg = f"(matched: {matched[:3]})" if score > 0 else ""
            # print(f"  📊 {doc_name}: {score:.1f} {match_msg}")

        return scores

    def route_query(self, query: str, verbose: bool = True) -> RouteResult:
        if verbose:
            print(f"\n🧭 ROUTING: '{query}'")
            print("-" * 70)

        lang = self.detect_language(query)
        article_num = self.extract_article_number(query)

        if article_num:
            scores = self.score_document_relevance(query, lang)
            if scores:
                best_doc = max(scores.keys(), key=scores.get)
                if scores[best_doc] > 0:
                    if verbose:
                        print(
                            f"✅ Direct article lookup: Article {article_num} in {best_doc}"
                        )
                    return RouteResult(
                        route_type="specific_article",
                        target_documents=[best_doc],
                        target_article=article_num,
                        confidence=1.0,
                        reasoning=f"Explicit article {article_num} in {best_doc}",
                    )

        scores = self.score_document_relevance(query, lang)

        if not scores or max(scores.values()) == 0:
            if verbose:
                print("⚠️  No keywords matched - searching all documents")
            return RouteResult(
                route_type="general_search",
                target_documents=list(self.document_keywords.keys()),
                target_article=None,
                confidence=0.3,
                reasoning="No specific document detected",
            )

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_doc, top_score = sorted_docs[0]

        # Strong match if 3x better than second
        if len(sorted_docs) > 1:
            second_score = sorted_docs[1][1]
            if top_score >= 3 * second_score and top_score >= 2:
                if verbose:
                    print(f"✅ STRONG MATCH: {top_doc} (routing only to this document)")
                return RouteResult(
                    route_type="specific_document",
                    target_documents=[top_doc],
                    target_article=None,
                    confidence=0.9,
                    reasoning=f"Strong keyword match for {top_doc}",
                )

        # Good match
        if top_score >= 2:
            if verbose:
                print(f"✅ GOOD MATCH: {top_doc} (primary target)")
            return RouteResult(
                route_type="specific_document",
                target_documents=[top_doc],
                target_article=None,
                confidence=0.7,
                reasoning=f"Good keyword match for {top_doc}",
            )

        # Multiple documents
        top_docs = [doc for doc, score in sorted_docs[:3] if score > 0]
        if verbose:
            print(f"⚠️  Multiple relevant: {', '.join(top_docs)}")
        return RouteResult(
            route_type="specific_document",
            target_documents=top_docs,
            target_article=None,
            confidence=0.5,
            reasoning=f"Multiple documents: {', '.join(top_docs)}",
        )


# ============================================================================
# MAIN RAG SYSTEM CLASS
# ============================================================================


class LegalRAGSystem:
    def __init__(self, project_dir="."):
        self.project_dir = project_dir
        self.models_dir = f"{project_dir}/models"
        self.graph_cache_dir = f"{project_dir}/graph_cache"
        self.results_dir = f"{project_dir}/results"
        self.data_dir = f"{project_dir}/data"

        for d in [self.models_dir, self.graph_cache_dir, self.results_dir]:
            os.makedirs(d, exist_ok=True)

        self.router = LegalQueryRouter()
        self.embedding_model = None
        self.articles = []
        self.article_embeddings = {}
        self.bm25 = None

        self.law_files = [
            (
                f"{self.data_dir}/egyptian civil code (3)_extracted_direct.txt",
                "Egyptian Civil Code",
            ),
            (f"{self.data_dir}/CBE Law No. 194 of 2020_extracted.txt", "CBE Law"),
            (
                f"{self.data_dir}/التصرف-فى-املاك-الدوله-تقنين-وضع-اليد_extracted.txt",
                "State Property Law",
            ),
            (
                f"{self.data_dir}/القانون-رقم-14-لسنة-2025-بإصدار-قانون-العمل_extracted.txt",
                "Labor Law",
            ),
            (
                f"{self.data_dir}/Noor-Book.com  القانون التجاري المصري وفقا لآخر التشريعات_extracted.txt",
                "Commercial Law",
            ),
        ]

    def load_or_process_documents(self):
        articles_path = f"{self.graph_cache_dir}/articles_ultimate.pkl"

        if os.path.exists(articles_path):
            print("Loading cached articles...")
            with open(articles_path, "rb") as f:
                self.articles = pickle.load(f)
        else:
            print("Processing documents...")
            documents = {}
            for filepath, doc_name in self.law_files:
                if not os.path.exists(filepath):
                    print(f"Warning: File not found: {filepath}")
                    continue

                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        raw_text = f.read()
                        cleaned_text = clean_ocr_text(raw_text)
                        cleaned_text = normalize_arabic_number(cleaned_text)
                        documents[doc_name] = cleaned_text
                except Exception as e:
                    print(f"Error loading {doc_name}: {e}")

            all_articles = []
            for doc_name, text in documents.items():
                articles = extract_articles_ultimate(text, doc_name)
                all_articles.extend(articles)

            self.articles = all_articles
            with open(articles_path, "wb") as f:
                pickle.dump(all_articles, f)

        print(f"Loaded {len(self.articles)} articles")

    def load_or_generate_embeddings(self):
        embeddings_path = f"{self.graph_cache_dir}/embeddings_ultimate.pkl"

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        if os.path.exists(embeddings_path):
            print("Loading cached embeddings...")
            with open(embeddings_path, "rb") as f:
                self.article_embeddings = pickle.load(f)
        else:
            print("Generating embeddings (this may take a while)...")
            batch_size = 32

            for i in range(0, len(self.articles), batch_size):
                batch = self.articles[i : i + batch_size]
                texts = [art["text"] for art in batch]
                embs = self.embedding_model.encode(
                    texts, convert_to_tensor=True, show_progress_bar=False
                )

                for j, art in enumerate(batch):
                    self.article_embeddings[art["article_id"]] = embs[j]

            with open(embeddings_path, "wb") as f:
                pickle.dump(self.article_embeddings, f)

        print(f"Loaded {len(self.article_embeddings)} embeddings")

    def build_bm25_index(self):
        print("Building BM25 index...")
        tokenized = [re.findall(r"\w+", art["text"].lower()) for art in self.articles]
        self.bm25 = BM25Okapi(tokenized)

    def initialize(self):
        print("Initializing RAG System...")
        self.load_or_process_documents()
        self.load_or_generate_embeddings()
        self.build_bm25_index()
        print("Initialization complete.")

    def search(self, query, top_k=5, verbose=False):
        # 1. Route
        route = self.router.route_query(query, verbose=verbose)

        # 2. Filter
        if route.route_type == "specific_article" and route.target_article:
            # Try to find exact match first
            for art in self.articles:
                if (
                    art["doc_name"] in route.target_documents
                    and art["article_number"] == route.target_article
                ):
                    if verbose:
                        print(f"Found exact article match: {art['article_id']}")
                    return [(art, 1.0)], route

        filtered_articles = []
        if route.route_type == "specific_document":
            filtered_articles = [
                a for a in self.articles if a["doc_name"] in route.target_documents
            ]
        else:
            filtered_articles = self.articles

        if not filtered_articles:
            if verbose:
                print("No articles found after filtering, reverting to all.")
            filtered_articles = self.articles

        # 3. Hybrid Search
        expanded_query = expand_query(query)
        q_emb = self.embedding_model.encode(expanded_query, convert_to_tensor=True)

        # Semantic scores
        semantic_scores = {}
        for art in filtered_articles:
            sim = torch.nn.functional.cosine_similarity(
                q_emb.unsqueeze(0),
                self.article_embeddings[art["article_id"]].unsqueeze(0),
            ).item()
            semantic_scores[art["article_id"]] = sim

        # Keyword scores (BM25)
        # Note: Recalculating BM25 on subset is expensive/complex to implement perfectly cleanly
        # without re-indexing. For simplicity using global BM25 but just checking candidates.
        # Ideally we'd use the global scores but filter them.

        query_tokens = re.findall(r"\w+", expanded_query.lower())
        all_bm25_scores = self.bm25.get_scores(query_tokens)

        # Combine
        combined_scores = []
        doc_counts = Counter([a["doc_name"] for a in self.articles])

        for i, art in enumerate(self.articles):
            if art not in filtered_articles:
                continue

            sem_score = semantic_scores.get(art["article_id"], 0)
            bm25_score = all_bm25_scores[i]

            # Normalize BM25 roughly (assuming max ~20 usually)
            bm25_norm = min(bm25_score / 15.0, 1.0)

            final_score = 0.4 * sem_score + 0.6 * bm25_norm

            # Routing boost
            final_score *= 1 + route.confidence * 0.3

            # Small doc boost
            count = doc_counts[art["doc_name"]]
            if count < 20:
                final_score *= 1.5
            elif count < 50:
                final_score *= 1.25

            combined_scores.append((art, final_score))

        combined_scores.sort(key=lambda x: x[1], reverse=True)
        return combined_scores[:top_k], route

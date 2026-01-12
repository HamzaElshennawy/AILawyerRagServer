import ollama
import google.generativeai as genai
from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_engine import LegalRAGSystem
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Initialize RAG System
logger.info("Initializing RAG System...")
rag_system = LegalRAGSystem()
rag_system.initialize()
logger.info("RAG System initialized and ready.")

# Configure Gemini
# TODO: Move API key to .env
GEMINI_API_KEY = "AIzaSyBQanrjyRMVUxKrQN6KSUijXpf-8TgbvlY"
genai.configure(api_key=GEMINI_API_KEY)


def generate_answer(query, retrieved_items, model):
    """
    Generates an answer using Ollama based on retrieved context.
    """
    context_str = ""
    for item, score in retrieved_items:
        context_str += f"\n--- Article {item['article_number']} from {item['doc_name']} ---\n{item['text']}\n"

    prompt = f"""You are an expert Egyptian legal assistant. Answer the user's question based ONLY on the provided legal context.
    
    Context:
    {context_str}
    
    Question: {query}
    
    Answer (in Arabic if the question is Arabic, English otherwise):"""

    logger.info(f"Sending prompt to Model ({model})...")
    start = time.time()

    try:
        if "gemini" in model.lower():
            # System Instructions for Gemini
            system_instruction = """
IMPORTANT SYSTEM INSTRUCTION:
1. DETECT the language of the user\'s message (e.g., English, Arabic, etc.).
2. RESPOND ONLY in that detected language. Do not switch languages.
3. FORMAT your response using clean Markdown for optimal UI rendering:
   - Use H2 (##) or H3 (###) for section headers.
   - Use bullet points (-) for lists.
   - Use bold (**) for emphasis.
   - Keep paragraphs short and readable.
   - Do NOT use code blocks unless strictly necessary for code.
            """

            # Combine system instruction with the prompt and context
            # Gemini Python SDK supports system_instruction on model init, but here we can just prepend it or use a specific call
            # For simplicity and per request format, we will prepend it to the final user prompt or use the generation config properly if needed.
            # However, the user provided a block called `systemInstruction`.

            final_prompt = f"{system_instruction}\n\nUSER MESSAGE:\n{prompt}"

            gemini_model = genai.GenerativeModel(model)
            response = gemini_model.generate_content(final_prompt)

            elapsed = time.time() - start
            logger.info(f"Generated with Gemini in {elapsed:.2f}s")
            return response.text

        else:
            # Fallback to Ollama
            response = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )
        elapsed = time.time() - start
        logger.info(f"Generated in {elapsed:.2f}s")
        return response["message"]["content"]
    except Exception as e:
        logger.error(f"Error communicating with Model: {e}")
        return f"Error: {str(e)}"


@app.route("/api/query", methods=["POST"])
def query_rag():
    data = request.json

    if not data or "query" not in data:
        return jsonify({"error": "Missing query in request body"}), 400

    query = data["query"]
    model = data.get(
        "model", "gemini-3-pro-preview"
    )  # Default to what worked for the user
    top_k = data.get("top_k", 3)

    logger.info(f"Received query: {query}")

    # 1. Retrieve
    retrieved_items, route_info = rag_system.search(query, top_k=top_k, verbose=True)

    # Format sources for response
    sources = []
    for item, score in retrieved_items:
        sources.append(
            {
                "doc_name": item["doc_name"],
                "article_number": item["article_number"],
                "text": item["text"],
                "score": float(score),  # Convert numpy float/tensor to python float
            }
        )

    # 2. Generate
    if retrieved_items:
        answer = generate_answer(query, retrieved_items, model)
    else:
        answer = "I could not find any relevant documents in the legal database to answer your question."

    response = {
        "query": query,
        "answer": answer,
        "sources": sources,
        "routing": {
            "type": route_info.route_type,
            "target_documents": route_info.target_documents,
            "confidence": route_info.confidence,
        },
    }

    return jsonify(response)


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "articles_loaded": len(rag_system.articles)})


if __name__ == "__main__":
    port = 5000
    logger.info(f"Starting server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)

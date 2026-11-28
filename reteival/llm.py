import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from reteival.retriever import context_retriever, rerank_chunks

# Ensure environment variables are loaded
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# Initialize the Groq client (automatically picks up the GROQ_API_KEY environment variable)
client = Groq()
model_name = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")


def should_perform_retrieval(query: str) -> bool:
    """Ask the LLM to classify if the query requires retrieval search of the sop_chunks collection in qdrant."""
    router_prompt = f"""You are a query classifier. Decide if the user question requires searching Sop_chunks in qdrant or if it's a general greeting/chit-chat.
Reply ONLY with 'YES' if it requires document lookup, or 'NO' if it does not.
Question: {query}
Answer:"""

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": router_prompt}],
        temperature=0.0,  # Best for classification tasks
        max_tokens=10,
    )
    decision = response.choices[0].message.content.strip().upper()
    return "YES" in decision


def answer_query(query: str, top_k: int = 5) -> dict:
    """
    Process user query:
    1. Classifies if retrieval is needed.
    2. If yes: retrieves and reranks top_k chunks, forms grounded context, and generates answer.
    3. If no: responds directly conversationally.
    """
    needs_retrieval = should_perform_retrieval(query)

    if needs_retrieval:
        # Retrieve and rerank chunks using the integrated CrossEncoder reranker
        retrieved_chunks = context_retriever(query, top_k=top_k, rerank=True)
        context_text = "\n\n---\n\n".join([c["text"] for c in retrieved_chunks])

        prompt = f"""You are a helpful assistant researcher who answers user query based on the given context only. If the context does not contain the information to add the user query, clearly state "The information is not available". Do not invent information.
Context:
{context_text}
Question: {query}
Answer:"""

        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}], 
            max_tokens = 900
        )
        return {
            "answer": response.choices[0].message.content,
            "retrieval_performed": True,
            "sources": [c["source"] for c in retrieved_chunks],
        }
    else:
        # Direct conversational response from the LLM
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": query}], 
            max_tokens = 900
        )
        return {
            "answer": response.choices[0].message.content,
            "retrieval_performed": False,
            "sources": [],
        }
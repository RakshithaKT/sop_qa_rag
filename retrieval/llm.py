import json
import logging
from typing import Any

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL
from retrieval.memory import session_memory
from retrieval.retriever import context_retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

_gemini_client = None


def get_gemini_client() -> genai.Client:
    """Lazy initialization of Google GenAI (Gemini) client."""
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def __getattr__(name: str) -> Any:
    if name == "client":
        return get_gemini_client()
    if name == "model_name":
        return GEMINI_MODEL
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def should_perform_retrieval(query: str) -> bool:
    """Ask Gemini to classify if the query requires retrieval search of the sop_chunks collection in Qdrant."""
    client = get_gemini_client()
    router_prompt = f"""You are a query classifier. Decide if the user question requires searching Sop_chunks in qdrant or if it's a general greeting/chit-chat.
Reply ONLY with 'YES' if it requires document lookup, or 'NO' if it does not.
Question: {query}
Answer:"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=router_prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=10,
        ),
    )
    decision = (response.text or "").strip().upper()
    return "YES" in decision


def route_and_rewrite_query(query: str, memory_context: str) -> tuple[bool, str]:
    """
    When session memory is present, combine routing and standalone query rewriting
    into a single LLM call so Qdrant can retrieve the right chunks for follow-up questions.
    Returns (needs_retrieval, standalone_query).
    """
    if not memory_context:
        return should_perform_retrieval(query), query

    client = get_gemini_client()
    prompt = f"""Given the conversation history and the user's latest message:
1. Decide if answering requires searching the uploaded technical/SOP documents in Qdrant.
2. Rewrite the latest message into a standalone search query resolving pronouns/references (like "it", "that", "the second one") using the conversation history.

Respond ONLY with valid JSON in this exact format:
{{"needs_retrieval": true, "standalone_query": "..."}}

Conversation History:
{memory_context}

Latest User Message: {query}
JSON:"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=150,
            response_mime_type="application/json",
        ),
    )
    raw = (response.text or "").strip()
    try:
        parsed = json.loads(raw)
        needs = bool(parsed.get("needs_retrieval", True))
        standalone = str(parsed.get("standalone_query") or query).strip()
        return needs, standalone
    except Exception:
        log.warning("Could not parse router/rewrite JSON '%s'; falling back to direct router.", raw)
        return should_perform_retrieval(query), query


def summarize_memory(existing_summary: str, _overflow_text: str = "") -> str:
    """
    Compress the running session summary while preserving exact technical terms,
    component names, numbers, and document filenames.
    """
    client = get_gemini_client()
    prompt = f"""Condense the following conversation memory into a concise summary.
Preserve ALL exact technical terms, component identifiers, numbers, metrics, and document filenames.
Remove filler, greetings, and repetition. Do not invent facts.

Conversation Memory:
{existing_summary}

Concise Summary:"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=300,
        ),
    )
    return (response.text or "").strip()


def answer_query(query: str, top_k: int = 5, session_id: str | None = None) -> dict:
    """
    Process user query with optional session memory:
    1. Loads session summary + recent turns if session_id is provided.
    2. Routes (and rewrites follow-ups into a standalone query when memory exists).
    3. If retrieval is needed: fetches, reranks, and filters chunks from Qdrant.
    4. Generates answer with Gemini and updates session memory.
    """
    client = get_gemini_client()
    memory_context = session_memory.get_context(session_id)
    needs_retrieval, standalone_query = route_and_rewrite_query(query, memory_context)

    memory_block = f"Conversation History:\n{memory_context}\n\n" if memory_context else ""

    if needs_retrieval:
        retrieved_chunks = context_retriever(standalone_query, top_k=top_k, rerank=True)
        context_text = "\n\n---\n\n".join([c["text"] for c in retrieved_chunks])

        prompt = f"""You are a helpful assistant researcher who answers user query based on the given context only. If the context does not contain the information to answer the user query, clearly state "The information is not available". Do not invent information.
{memory_block}Context:
{context_text}
Question: {query}
Answer:"""

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=900,
            ),
        )
        answer_text = response.text or ""
        sources = [c["source"] for c in retrieved_chunks]
        retrieval_performed = True
    else:
        direct_prompt = f"{memory_block}User: {query}\nAssistant:" if memory_block else query
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=direct_prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=900,
            ),
        )
        answer_text = response.text or ""
        sources = []
        retrieval_performed = False

    session_memory.append_turn(
        session_id=session_id,
        user_query=query,
        assistant_answer=answer_text,
        summarizer_fn=summarize_memory,
    )

    return {
        "answer": answer_text,
        "retrieval_performed": retrieval_performed,
        "sources": sources,
    }

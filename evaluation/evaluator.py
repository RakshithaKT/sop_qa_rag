"""
RAG Evaluator using RAGAS framework (Qwen via Groq for Generation)

Evaluates:
  1. Context Precision: Measures whether all ground-truth relevant items in the contexts are ranked high.
  2. Context Recall: Measures how well the retrieved context aligns with the annotated ground truth context.
  3. Faithfulness: Measures whether the LLM generated response is strictly grounded in the retrieved context.
  4. Answer Relevancy: Measures how relevant the generated answer is to the prompt/question.

Workflow:
  - Loads queries, ground truth references, and reference contexts from dataset.
  - Queries Qdrant vector database using context_retriever to obtain top-k retrieved chunks.
  - Generates responses with Qwen via Groq using the retrieved context.
  - Formats results into a Hugging Face Dataset.
  - Evaluates using RAGAS `evaluate` with Langchain's ChatGroq and HuggingFace Embeddings.
  - Outputs formatted score tables, dataset averages, and saves results to CSV and JSON.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import sys
import types

# Workaround for Ragas importing deprecated vertexai from langchain_community
if "langchain_community.chat_models.vertexai" not in sys.modules:
    dummy_vertex = types.ModuleType("langchain_community.chat_models.vertexai")
    dummy_vertex.ChatVertexAI = type("ChatVertexAI", (object,), {})
    sys.modules["langchain_community.chat_models.vertexai"] = dummy_vertex

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_env():
    """Load environment variables from .env file if present."""
    env_paths = [
        PROJECT_ROOT / ".env",
        Path.cwd() / ".env",
        Path(__file__).parent / ".env",
    ]
    for env_path in env_paths:
        if env_path.is_file():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip("'\"")
                        if key and key not in os.environ:
                            os.environ[key] = val
            break

load_env()

DEFAULT_DATASET = Path(__file__).parent / "ragas_evaluation_dataset.json"
DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"
DEFAULT_QWEN_MODEL = os.environ.get("GEMINI_MODEL", "gemini-helium")


def generate_qwen_response(
    gemini_client: Any,
    query: str,
    retrieved_context: str,
    model: str = DEFAULT_QWEN_MODEL,
) -> str:
    """Generate an answer from Gemini (main LLM) using retrieved context."""
    from google.genai import types

    prompt = f"""You are a Research assistant for answering questions related to application of AI in electronics and related topics.
Use ONLY the following context to answer the question. If the answer cannot be found in the context, say "I don't know based on the provided documents." Do not invent information.

Context:
{retrieved_context}

Question: {query}
Answer:"""

    response = gemini_client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=900,
        ),
    )
    return (response.text or "").strip()


def run_evaluation(
    dataset_path: Path,
    limit: Optional[int] = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    qwen_model: str = DEFAULT_QWEN_MODEL,
    output_dir: Optional[Path] = None,
):
    """Run full evaluation pipeline using RAGAS."""
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key or "your_groq_api_key_here" in groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Please set GROQ_API_KEY in your environment or sop_qa_rag/.env file."
        )

    # Imports scoped here so the script fails gracefully if they aren't installed yet
    from google import genai
    from datasets import Dataset
    from ragas import evaluate, RunConfig
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    )
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from retrieval.retriever import context_retriever

    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Please set GEMINI_API_KEY in your environment or sop_qa_rag/.env file."
        )
    gemini_client = genai.Client(api_key=gemini_api_key)

    # Configure Judge LLM and Embeddings for Ragas
    print(f"Initializing Ragas Judge LLM ({judge_model}) and Embeddings...")
    ragas_llm = ChatGroq(model_name=judge_model, 
                        temperature=0.0,
                        groq_api_key=groq_api_key, 
                        request_timeout = 300,
                        max_retries = 5,)
    # Ragas answer_relevancy requires an embedding model. We use standard BGE embeddings locally.
    ragas_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at: {dataset_path}")

    print(f"Loading evaluation dataset from: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset_json = json.load(f)

    if limit and limit > 0:
        dataset_json = dataset_json[:limit]
        print(f"Evaluating subset of {limit} queries.")
    else:
        print(f"Evaluating full dataset ({len(dataset_json)} queries).")

    # Data structure required by RAGAS
    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    # Step 1: Run Generation loop
    for idx, item in enumerate(dataset_json, 1):
        query = item.get("user_input") or item.get("question", "")
        ref_answer = item.get("reference") or item.get("ground_truth", "")
        
        print(f"\n[{idx}/{len(dataset_json)}] Query: {query}")

        print("  -> Retrieving context from Qdrant...")
        retrieved_chunks = context_retriever(query, top_k=5)
        # Ragas expects `contexts` as a list of strings
        context_list = [c["text"] for c in retrieved_chunks]
        retrieved_context_text = "\n\n---\n\n".join(context_list)

        print(f"  -> Generating response with Gemini ({qwen_model})...")
        generated_answer = generate_qwen_response(
            gemini_client=gemini_client,
            query=query,
            retrieved_context=retrieved_context_text,
            model=qwen_model,
        )

        data["question"].append(query)
        data["answer"].append(generated_answer)
        data["contexts"].append(context_list)
        data["ground_truth"].append(ref_answer)
        
        time.sleep(2.0) # Small delay for Groq generation limits

    # Step 2: Convert to HuggingFace Dataset
    hf_dataset = Dataset.from_dict(data)

    # Step 3: Evaluate using RAGAS
    print("\nStarting RAGAS Evaluation. This may take some time...")
    metrics = [
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy
    ]
    
    run_config = RunConfig(
        timeout = 360,
        max_workers =2, 
        max_retries = 10,
        max_wait = 60,
    )
    result = evaluate(
        hf_dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings, 
        run_config = run_config,
    )

    # Step 4: Display and Save Results
    print("\n" + "=" * 90)
    print(" " * 32 + "RAGAS EVALUATION RESULTS SUMMARY")
    print("=" * 90)
    print(result) # Prints aggregate dataset scores (mean across dataset)
    print("=" * 90 + "\n")

    # Convert results back to pandas dataframe for export
    df_results = result.to_pandas()
    
    out_dir = output_dir or Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "ragas_evaluation_results.csv"
    df_results.to_csv(csv_path, index=False)
    
    json_path = out_dir / "ragas_evaluation_results.json"
    df_results.to_json(json_path, orient="records", indent=2)

    print(f"Detailed CSV results saved to: {csv_path}")
    print(f"Detailed JSON results saved to: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG with Qwen and RAGAS framework.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries to evaluate (e.g. --limit 3 for quick test).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        help=f"Judge model name on Groq (default: {DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--qwen-model",
        type=str,
        default=DEFAULT_QWEN_MODEL,
        help=f"Qwen model name on Groq (default: {DEFAULT_QWEN_MODEL}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save evaluation results CSV and JSON.",
    )

    args = parser.parse_args()

    run_evaluation(
        dataset_path=args.dataset,
        limit=args.limit,
        judge_model=args.judge_model,
        qwen_model=args.qwen_model,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
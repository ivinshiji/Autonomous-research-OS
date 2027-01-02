"""
End-to-end RAGAS evaluation script.

Generates a synthetic QA test set from the sample research PDFs in
`data/papers`, runs it through two pipelines:

    1. Naive RAG      - single dense-retrieval pass, no grading/correction
    2. Corrective RAG - the full Autonomous Research OS LangGraph pipeline

...and computes RAGAS metrics (Faithfulness, Answer Relevancy, Context
Precision, Context Recall) for each, printing a clean benchmark comparison
table at the end.

Usage:
    python -m evaluation.evaluate_ragas --n-questions 5
    python -m evaluation.evaluate_ragas --n-questions 5 --output results.csv

The RAGAS judge runs on Groq too (RAGAS_JUDGE_MODEL, default
openai/gpt-oss-20b), so no OpenAI key is needed. On Groq's free tier, keep
--n-questions at about 5: each question costs roughly 30 LLM calls in total.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import date
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import Dataset
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig
from tabulate import tabulate

from app.chains import get_embeddings, get_llm
from app.config import logger, settings
from app.graph import compile_app, run_query
from app.ingest import ingest_papers_dir
from app.retriever import build_hybrid_retriever


# --------------------------------------------------------------------------- #
# 1. Synthetic test-set generation
# --------------------------------------------------------------------------- #
_QA_GEN_SYSTEM = """You are generating a synthetic evaluation set for a RAG system that
answers questions about academic papers.

Given a chunk of paper text, write ONE question that:
- Is answerable using ONLY the information in this chunk.
- Requires understanding the content (not a trivial word-match question).
- Sounds like a real question a researcher would ask.

Also provide the ground-truth answer, written strictly from the chunk.

Respond ONLY as compact JSON: {{"question": "...", "ground_truth": "..."}}"""

_qa_gen_prompt = ChatPromptTemplate.from_messages(
    [("system", _QA_GEN_SYSTEM), ("human", "Chunk:\n\n{chunk}")]
)


def generate_synthetic_testset(chunks: List, n_questions: int, seed: int = 42) -> List[Dict[str, str]]:
    """Sample `n_questions` chunks and synthesize a (question, ground_truth)
    pair from each using the configured LLM."""
    random.seed(seed)
    sample_size = min(n_questions, len(chunks))
    sampled_chunks = random.sample(chunks, sample_size)

    llm = get_llm(temperature=0.3)
    gen_chain = _qa_gen_prompt | llm

    testset: List[Dict[str, str]] = []
    for chunk in sampled_chunks:
        try:
            raw = gen_chain.invoke({"chunk": chunk.page_content}).content
            cleaned = raw.strip().strip("```").replace("json", "", 1).strip()
            parsed = json.loads(cleaned)
            testset.append(
                {
                    "question": parsed["question"],
                    "ground_truth": parsed["ground_truth"],
                    "source_chunk": chunk.metadata.get("source", "unknown"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[testset_gen] Skipping chunk due to generation/parse error: {exc}")
            continue

    logger.info(f"Generated {len(testset)} synthetic QA pairs")
    return testset


# --------------------------------------------------------------------------- #
# 2. Naive RAG baseline (single dense retrieval pass, no correction)
# --------------------------------------------------------------------------- #
def run_naive_rag(question: str, vector_store, k: int = 6) -> Dict[str, object]:
    from app.chains import build_generation_chain

    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(
        f"[source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
    )

    generation_chain = build_generation_chain()
    answer = generation_chain.invoke({"context": context, "question": question})

    return {"answer": answer, "contexts": [d.page_content for d in docs]}


# --------------------------------------------------------------------------- #
# 3. Corrective RAG (full LangGraph pipeline)
# --------------------------------------------------------------------------- #
def run_corrective_rag(question: str, app) -> Dict[str, object]:
    result = run_query(app, question, thread_id=f"eval-{hash(question)}")
    return {
        "answer": result.get("generation") or "",
        "contexts": [d.page_content for d in result.get("documents", [])],
    }


# --------------------------------------------------------------------------- #
# 4. RAGAS scoring
# --------------------------------------------------------------------------- #
def _ragas_judge():
    """RAGAS defaults to OpenAI (gpt-4o-mini) when no judge is given, which
    fails without an OpenAI key. Use the project's own providers instead: a
    Groq model as the judge and the local embeddings for answer relevancy."""
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        judge_model = os.getenv("RAGAS_JUDGE_MODEL", "openai/gpt-oss-20b")
        judge = ChatGroq(model=judge_model, temperature=0.0, api_key=settings.groq_api_key)
    else:
        judge = get_llm(temperature=0.0)
    return LangchainLLMWrapper(judge), LangchainEmbeddingsWrapper(get_embeddings())


# One request at a time with long back-off, so free-tier rate limits slow the
# run down instead of failing it.
_RUN_CONFIG = RunConfig(max_workers=1, max_retries=10, max_wait=60, timeout=300)


def score_pipeline(records: List[Dict[str, object]], testset: List[Dict[str, str]]) -> Dict[str, float]:
    """Run RAGAS metrics over a list of {answer, contexts} records paired
    with the synthetic testset's questions/ground truths."""
    ragas_dataset = Dataset.from_dict(
        {
            "question": [t["question"] for t in testset],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] for r in records],
            "ground_truth": [t["ground_truth"] for t in testset],
        }
    )

    judge_llm, judge_embeddings = _ragas_judge()
    result = evaluate(
        ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=_RUN_CONFIG,
    )
    return result.to_pandas()[
        ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    ].mean().to_dict()


# --------------------------------------------------------------------------- #
# 5. Orchestration
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Naive RAG vs Corrective RAG using RAGAS")
    parser.add_argument("--n-questions", type=int, default=5, help="Number of synthetic QA pairs to generate")
    parser.add_argument("--output", type=str, default=None, help="Optional CSV path to save the benchmark table")
    args = parser.parse_args()

    logger.info("Loading & chunking papers...")
    chunks = ingest_papers_dir(settings.papers_dir)

    logger.info("Building hybrid retriever / vector store...")
    hybrid_retriever = build_hybrid_retriever(chunks)
    vector_store = hybrid_retriever.vector_retriever.vectorstore

    logger.info("Generating synthetic test set...")
    testset = generate_synthetic_testset(chunks, n_questions=args.n_questions)
    if not testset:
        raise RuntimeError("No synthetic QA pairs were generated -- check LLM connectivity/papers directory.")

    logger.info("Compiling Corrective RAG graph...")
    crag_app = compile_app(hybrid_retriever, checkpointer=MemorySaver())

    naive_records, crag_records = [], []
    for item in testset:
        q = item["question"]
        logger.info(f"Evaluating question: {q!r}")

        naive_records.append(run_naive_rag(q, vector_store))
        crag_records.append(run_corrective_rag(q, crag_app))

    logger.info("Scoring Naive RAG with RAGAS...")
    naive_scores = score_pipeline(naive_records, testset)

    logger.info("Scoring Corrective RAG with RAGAS...")
    crag_scores = score_pipeline(crag_records, testset)

    # --- Benchmark summary table ---
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    rows = []
    for metric in metrics:
        naive_val = naive_scores.get(metric, float("nan"))
        crag_val = crag_scores.get(metric, float("nan"))
        delta = crag_val - naive_val
        rows.append(
            [
                metric.replace("_", " ").title(),
                f"{naive_val:.3f}",
                f"{crag_val:.3f}",
                f"{delta:+.3f}",
            ]
        )

    table_str = tabulate(
        rows,
        headers=["Metric", "Naive RAG", "Corrective RAG (this system)", "Δ Improvement"],
        tablefmt="github",
    )

    print("\n" + "=" * 90)
    print(f"RAGAS BENCHMARK SUMMARY  (n={len(testset)} synthetic questions)")
    print("=" * 90)
    print(table_str)
    print("=" * 90 + "\n")

    # Save a Markdown copy for the README.
    results_md = Path("evaluation") / "results.md"
    results_md.write_text(
        f"RAGAS benchmark, {date.today().isoformat()}: {len(testset)} synthetic questions "
        f"from the sample papers in data/papers. Pipeline LLM: {settings.groq_chat_model}; "
        f"judge: {os.getenv('RAGAS_JUDGE_MODEL', 'openai/gpt-oss-20b')}.\n\n"
        + table_str + "\n",
        encoding="utf-8",
    )
    logger.info(f"Markdown results saved to {results_md}")

    if args.output:
        df = pd.DataFrame(rows, columns=["Metric", "Naive RAG", "Corrective RAG", "Delta"])
        df.to_csv(args.output, index=False)
        logger.info(f"Benchmark table saved to {args.output}")


if __name__ == "__main__":
    main()

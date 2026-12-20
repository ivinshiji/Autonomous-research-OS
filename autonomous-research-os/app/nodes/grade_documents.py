"""Document relevance grader node: filters retrieved chunks with an LLM grader
and decides whether corrective action (rewrite / web search) is needed."""
from __future__ import annotations

from app.chains import build_retrieval_grader_chain
from app.config import logger, settings
from app.state import GraphState

_grader_chain = build_retrieval_grader_chain()


def grade_documents(state: GraphState) -> GraphState:
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    for doc in documents:
        try:
            grade = _grader_chain.invoke({"question": question, "document": doc.page_content})
            is_relevant = grade.binary_score == "yes"
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[grade_documents] Grader call failed, keeping doc as fallback: {exc}")
            is_relevant = True  # fail-open: don't silently drop context on a transient LLM error

        source = doc.metadata.get("source", "unknown")
        logger.info(f"[grade_documents] {source}: relevant={is_relevant}")
        if is_relevant:
            filtered_docs.append(doc)

    total = len(documents)
    relevant = len(filtered_docs)
    confidence = relevant / total if total else 0.0

    # Trigger corrective web search when too little relevant local context survives
    web_search_needed = confidence < 0.5

    evaluation_scores = {
        **state.get("evaluation_scores", {}),
        "relevant_doc_count": relevant,
        "total_doc_count": total,
        "retrieval_confidence": round(confidence, 3),
    }

    logger.info(
        f"[grade_documents] {relevant}/{total} chunks relevant "
        f"(confidence={confidence:.2f}); web_search_needed={web_search_needed}"
    )

    return {
        **state,
        "documents": filtered_docs,
        "web_search_needed": web_search_needed,
        "evaluation_scores": evaluation_scores,
    }


def decide_after_grading(state: GraphState) -> str:
    """
    Conditional-edge function.

    - If enough relevant docs survived grading -> proceed to generate.
    - If not, and we still have corrective iterations left -> rewrite the query.
    - If iterations are exhausted -> fall back to external web search directly.
    """
    web_search_needed = state.get("web_search_needed", False)
    iteration_count = state.get("iteration_count", 0)

    if not web_search_needed:
        return "generate"

    if iteration_count < settings.max_corrective_iterations:
        return "transform_query"

    logger.warning("[grade_documents] Max corrective iterations reached -> forcing web_search")
    return "web_search"

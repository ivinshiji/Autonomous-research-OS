"""Query transformation / rewriter node."""
from __future__ import annotations

from app.chains import build_rewriter_chain
from app.config import logger
from app.state import GraphState

_rewriter_chain = build_rewriter_chain()


def transform_query(state: GraphState) -> GraphState:
    question = state["question"]
    iteration_count = state.get("iteration_count", 0)

    failure_reason = (
        "Local vector-store retrieval returned insufficient relevant context "
        "(too few chunks passed the relevance grader)."
    )

    try:
        rewritten = _rewriter_chain.invoke({"question": question, "failure_reason": failure_reason})
        rewritten = rewritten.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[transform_query] Rewrite failed, keeping original question: {exc}")
        rewritten = question

    logger.info(f"[transform_query] iteration={iteration_count + 1} rewritten -> {rewritten!r}")

    return {
        **state,
        "question": rewritten,
        "iteration_count": iteration_count + 1,
    }

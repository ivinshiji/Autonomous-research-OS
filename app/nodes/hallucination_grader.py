"""Hallucination grader node: verifies the generation is grounded strictly in
the retrieved context, and (secondarily) that it actually answers the
question. Loops back to regenerate/retry when checks fail, bounded by
`iteration_count` to avoid infinite loops."""
from __future__ import annotations

from app.chains import build_answer_grader_chain, build_hallucination_grader_chain
from app.config import logger, settings
from app.nodes.generate import _format_context
from app.state import GraphState

_hallucination_chain = build_hallucination_grader_chain()
_answer_grader_chain = build_answer_grader_chain()


def grade_generation(state: GraphState) -> GraphState:
    documents = state["documents"]
    generation = state["generation"]
    question = state["question"]
    context = _format_context(documents)

    try:
        hallucination_grade = _hallucination_chain.invoke({"context": context, "generation": generation})
        grounded = hallucination_grade.binary_score == "yes"
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[grade_generation] Hallucination grader failed, assuming grounded: {exc}")
        grounded = True
        hallucination_grade = None

    answer_addresses_question = "no"
    if grounded:
        try:
            answer_grade = _answer_grader_chain.invoke({"question": question, "generation": generation})
            answer_addresses_question = answer_grade.binary_score
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[grade_generation] Answer-usefulness grader failed, assuming 'yes': {exc}")
            answer_addresses_question = "yes"

    evaluation_scores = {
        **state.get("evaluation_scores", {}),
        "hallucination_grade": "grounded" if grounded else "not_grounded",
        "answer_addresses_question": answer_addresses_question,
    }

    if not grounded:
        unsupported = getattr(hallucination_grade, "unsupported_claims", None)
        logger.warning(f"[grade_generation] HALLUCINATION DETECTED. Unsupported claims: {unsupported}")
    else:
        logger.info(
            f"[grade_generation] Generation grounded=True, addresses_question={answer_addresses_question}"
        )

    # Count a failed check as one corrective iteration. Without this, the
    # "not_supported -> generate" loop never uses up the iteration budget and can
    # run until LangGraph's recursion limit, spending an LLM call each time.
    iteration_count = state.get("iteration_count", 0)
    if not grounded or answer_addresses_question == "no":
        iteration_count += 1

    return {**state, "evaluation_scores": evaluation_scores, "iteration_count": iteration_count}


def decide_after_generation_grading(state: GraphState) -> str:
    """
    Conditional-edge function after hallucination/answer grading.

    - grounded + addresses question         -> "useful"       (END)
    - grounded but off-topic                -> "not_useful"   (retry via rewrite, if budget remains)
    - not grounded                          -> "not_supported" (regenerate, if budget remains)
    - iteration budget exhausted either way -> "useful" (return best-effort answer rather than loop forever)
    """
    scores = state.get("evaluation_scores", {})
    iteration_count = state.get("iteration_count", 0)

    if iteration_count >= settings.max_corrective_iterations:
        logger.warning("[grade_generation] Iteration budget exhausted; returning best-effort answer.")
        return "useful"

    if scores.get("hallucination_grade") == "not_grounded":
        return "not_supported"

    if scores.get("answer_addresses_question") == "no":
        return "not_useful"

    return "useful"

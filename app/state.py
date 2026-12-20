"""
GraphState: the single source of truth passed between every LangGraph node.

Using a TypedDict (rather than a Pydantic model) is intentional here -- it is
the format LangGraph's StateGraph natively expects and diffs/merges on each
node transition. Field-level validation for anything that flows *into* the
state (LLM structured outputs, grader verdicts, etc.) is instead handled by
the Pydantic schemas in `chains.py`, and validated before being written here.
"""
from __future__ import annotations

from typing import List, Optional, TypedDict

from langchain_core.documents import Document


class EvaluationScores(TypedDict, total=False):
    """Running scorecard populated by grader nodes for observability/debug."""
    hallucination_grade: str          # "grounded" | "not_grounded"
    answer_addresses_question: str    # "yes" | "no"
    relevant_doc_count: int
    total_doc_count: int
    retrieval_confidence: float       # fraction of docs graded relevant


class GraphState(TypedDict):
    """
    Attributes:
        question: The current (possibly rewritten) user question.
        original_question: The question exactly as the user asked it.
        generation: The LLM-generated answer, once produced.
        documents: Currently retrieved/graded context chunks.
        web_search_needed: Flag set by the retrieval grader / router when
            local paper context is insufficient and an external academic
            search (arXiv/Tavily) should be triggered.
        route: Router decision -- "vectorstore" | "summarize" | "web_search".
        iteration_count: Number of corrective loops taken so far, used to
            cap infinite rewrite<->retrieve cycles.
        evaluation_scores: Scratchpad of grader outputs for logging/RAGAS.
        citations: Source identifiers attached to the final generation.
    """

    question: str
    original_question: str
    generation: Optional[str]
    documents: List[Document]
    web_search_needed: bool
    route: Optional[str]
    iteration_count: int
    evaluation_scores: EvaluationScores
    citations: List[str]

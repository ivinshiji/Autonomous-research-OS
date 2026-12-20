"""
Unit tests focused on the deterministic, non-LLM parts of the pipeline:
conditional-edge routing logic, RRF fusion math, and chunking behavior.

LLM-dependent nodes (router, graders, generation) are exercised via mocks
so these tests run offline/without API keys, per good CI practice.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from app.nodes.grade_documents import decide_after_grading
from app.nodes.hallucination_grader import decide_after_generation_grading
from app.nodes.router import decide_route
from app.retriever import reciprocal_rank_fusion
from app.state import GraphState


def _base_state(**overrides) -> GraphState:
    state: GraphState = {
        "question": "What method does the paper use?",
        "original_question": "What method does the paper use?",
        "generation": None,
        "documents": [],
        "web_search_needed": False,
        "route": None,
        "iteration_count": 0,
        "evaluation_scores": {},
        "citations": [],
    }
    state.update(overrides)
    return state


# --------------------------------------------------------------------------- #
# Router edge
# --------------------------------------------------------------------------- #
def test_decide_route_returns_stored_route():
    state = _base_state(route="web_search")
    assert decide_route(state) == "web_search"


def test_decide_route_defaults_to_vectorstore_when_missing():
    state = _base_state(route=None)
    assert decide_route(state) == "vectorstore"


# --------------------------------------------------------------------------- #
# Document-grading edge
# --------------------------------------------------------------------------- #
def test_decide_after_grading_proceeds_to_generate_when_confident():
    state = _base_state(web_search_needed=False, iteration_count=0)
    assert decide_after_grading(state) == "generate"


def test_decide_after_grading_rewrites_when_budget_remains():
    state = _base_state(web_search_needed=True, iteration_count=0)
    assert decide_after_grading(state) == "transform_query"


def test_decide_after_grading_falls_back_to_web_search_when_budget_exhausted():
    state = _base_state(web_search_needed=True, iteration_count=3)
    assert decide_after_grading(state) == "web_search"


# --------------------------------------------------------------------------- #
# Hallucination-grading edge
# --------------------------------------------------------------------------- #
def test_decide_after_generation_grading_useful():
    state = _base_state(
        iteration_count=0,
        evaluation_scores={"hallucination_grade": "grounded", "answer_addresses_question": "yes"},
    )
    assert decide_after_generation_grading(state) == "useful"


def test_decide_after_generation_grading_not_supported_triggers_regeneration():
    state = _base_state(
        iteration_count=0,
        evaluation_scores={"hallucination_grade": "not_grounded", "answer_addresses_question": "yes"},
    )
    assert decide_after_generation_grading(state) == "not_supported"


def test_decide_after_generation_grading_not_useful_triggers_rewrite():
    state = _base_state(
        iteration_count=0,
        evaluation_scores={"hallucination_grade": "grounded", "answer_addresses_question": "no"},
    )
    assert decide_after_generation_grading(state) == "not_useful"


def test_decide_after_generation_grading_stops_when_budget_exhausted():
    state = _base_state(
        iteration_count=3,
        evaluation_scores={"hallucination_grade": "not_grounded", "answer_addresses_question": "no"},
    )
    assert decide_after_generation_grading(state) == "useful"


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #
def test_reciprocal_rank_fusion_prioritizes_docs_ranked_highly_in_both_lists():
    doc_a = Document(page_content="a", metadata={"source": "a"})
    doc_b = Document(page_content="b", metadata={"source": "b"})
    doc_c = Document(page_content="c", metadata={"source": "c"})

    dense_retriever = MagicMock()
    dense_retriever.invoke.return_value = [doc_a, doc_b, doc_c]

    bm25_retriever = MagicMock()
    bm25_retriever.invoke.return_value = [doc_b, doc_a, doc_c]

    fused = reciprocal_rank_fusion("query", dense_retriever, bm25_retriever, k=3, rrf_k=60)
    fused_sources = [d.metadata["source"] for d in fused]

    # doc_a (rank1+rank2) and doc_b (rank2+rank1) should outrank doc_c (rank3+rank3)
    assert fused_sources[2] == "c"
    assert set(fused_sources[:2]) == {"a", "b"}


def test_reciprocal_rank_fusion_deduplicates_by_source():
    doc_a = Document(page_content="a", metadata={"source": "a"})

    dense_retriever = MagicMock()
    dense_retriever.invoke.return_value = [doc_a]
    bm25_retriever = MagicMock()
    bm25_retriever.invoke.return_value = [doc_a]

    fused = reciprocal_rank_fusion("query", dense_retriever, bm25_retriever, k=5, rrf_k=60)
    assert len(fused) == 1


# --------------------------------------------------------------------------- #
# Chunking sanity
# --------------------------------------------------------------------------- #
def test_chunk_documents_assigns_stable_source_ids():
    from app.ingest import chunk_documents

    page_doc = Document(page_content="A " * 2000, metadata={"page": 0})
    chunks = chunk_documents([page_doc], paper_stem="sample_paper", chunk_size=500, chunk_overlap=50)

    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == f"sample_paper_p1_c{i}"
        assert chunk.metadata["paper"] == "sample_paper"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Retrieval node: pulls candidate chunks from the hybrid retriever."""
from __future__ import annotations

from app.config import logger
from app.state import GraphState


def make_retrieve_node(retriever):
    """Factory so the compiled graph can be parameterized with a specific
    (already-built) hybrid retriever instance at app start-up."""

    def retrieve(state: GraphState) -> GraphState:
        question = state["question"]
        logger.info(f"[retrieve] Querying hybrid retriever for: {question!r}")
        documents = retriever.invoke(question)
        logger.info(f"[retrieve] Retrieved {len(documents)} candidate chunks")
        return {**state, "documents": documents}

    return retrieve

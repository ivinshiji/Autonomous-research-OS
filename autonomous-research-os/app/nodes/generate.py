"""Answer generation node and summarization node.

Both format retrieved documents into a `[source: <id>]`-tagged context block
so the generation prompt (see chains.py) can attach inline citations, and the
hallucination grader can later trace claims back to specific chunks.
"""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from app.chains import build_generation_chain, build_summary_chain
from app.config import logger
from app.state import GraphState

_generation_chain = build_generation_chain()
_summary_chain = build_summary_chain()


def _format_context(documents: List[Document]) -> str:
    blocks = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def generate(state: GraphState) -> GraphState:
    question = state["question"]
    documents = state["documents"]
    context = _format_context(documents)

    logger.info(f"[generate] Generating answer from {len(documents)} chunks")
    generation = _generation_chain.invoke({"context": context, "question": question})

    citations = sorted({doc.metadata.get("source", "unknown") for doc in documents})

    return {**state, "generation": generation, "citations": citations}


def summarize(state: GraphState) -> GraphState:
    question = state["question"]
    documents = state["documents"]
    context = _format_context(documents)

    logger.info(f"[summarize] Summarizing {len(documents)} chunks")
    generation = _summary_chain.invoke({"context": context, "question": question})

    citations = sorted({doc.metadata.get("source", "unknown") for doc in documents})

    return {**state, "generation": generation, "citations": citations}

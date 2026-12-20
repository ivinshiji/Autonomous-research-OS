"""
Full LangGraph state machine for the Autonomous Research OS Corrective RAG
pipeline.

Flow:

    START -> route_question -> {vectorstore | summarize | web_search}

    vectorstore -> retrieve -> grade_documents -> {
        generate                (enough relevant local context)
        transform_query -> retrieve   (loop, corrective re-retrieval)
        web_search               (iteration budget exhausted)
    }

    web_search -> generate

    summarize (direct path) -> retrieve -> summarize_node -> END

    generate -> grade_generation -> {
        END                      (grounded + answers the question)
        transform_query -> retrieve   (not grounded / not useful, retry)
    }
"""
from __future__ import annotations

from typing import Optional

from langgraph.graph import END, StateGraph

from app.config import logger
from app.nodes.generate import generate, summarize
from app.nodes.grade_documents import decide_after_grading, grade_documents
from app.nodes.hallucination_grader import decide_after_generation_grading, grade_generation
from app.nodes.retrieve import make_retrieve_node
from app.nodes.rewrite import transform_query
from app.nodes.router import decide_route, route_question
from app.nodes.web_search import web_search
from app.state import GraphState


def build_graph(retriever) -> StateGraph:
    """Construct (but do not compile) the StateGraph, parameterized by an
    already-built hybrid retriever instance."""
    retrieve_node = make_retrieve_node(retriever)

    workflow = StateGraph(GraphState)

    # --- Register nodes ---
    workflow.add_node("route_question", route_question)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)
    workflow.add_node("summarize_node", summarize)
    workflow.add_node("grade_generation", grade_generation)

    # --- Entry point ---
    workflow.set_entry_point("route_question")

    # --- Router fan-out ---
    workflow.add_conditional_edges(
        "route_question",
        decide_route,
        {
            "vectorstore": "retrieve",
            "summarize": "retrieve",
            "web_search": "web_search",
        },
    )

    # NOTE: both 'vectorstore' and 'summarize' routes retrieve first; they
    # diverge afterward based on the route stored in state (see below).
    workflow.add_conditional_edges(
        "retrieve",
        lambda state: "summarize_node" if state.get("route") == "summarize" else "grade_documents",
        {
            "summarize_node": "summarize_node",
            "grade_documents": "grade_documents",
        },
    )

    # --- Corrective loop after document grading ---
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "web_search": "web_search",
        },
    )

    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("web_search", "generate")

    # --- Post-generation hallucination / usefulness grading loop ---
    workflow.add_edge("generate", "grade_generation")
    workflow.add_conditional_edges(
        "grade_generation",
        decide_after_generation_grading,
        {
            "useful": END,
            "not_useful": "transform_query",
            "not_supported": "generate",
        },
    )

    # Summarization path exits directly (no hallucination-loop; summaries are
    # intentionally lower-stakes/high-level syntheses across many chunks).
    workflow.add_edge("summarize_node", END)

    return workflow


def compile_app(retriever, checkpointer: Optional[object] = None):
    """Build and compile the graph into a runnable LangGraph app.

    Pass a LangGraph checkpointer (e.g. `MemorySaver` or a SQLite/Postgres
    saver) to make the pipeline stateful across turns/threads.
    """
    workflow = build_graph(retriever)
    if checkpointer is not None:
        app = workflow.compile(checkpointer=checkpointer)
    else:
        app = workflow.compile()
    logger.info("Autonomous Research OS graph compiled.")
    return app


def run_query(app, question: str, thread_id: str = "default") -> GraphState:
    """Convenience helper to invoke the compiled graph with a fresh initial
    state for a single question, using `thread_id` for checkpointer-backed
    conversational continuity."""
    initial_state: GraphState = {
        "question": question,
        "original_question": question,
        "generation": None,
        "documents": [],
        "web_search_needed": False,
        "route": None,
        "iteration_count": 0,
        "evaluation_scores": {},
        "citations": [],
    }
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(initial_state, config=config)

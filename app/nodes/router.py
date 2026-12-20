"""Router node: decides vectorstore vs. summarize vs. web_search."""
from __future__ import annotations

from app.chains import build_router_chain
from app.config import logger
from app.state import GraphState

_router_chain = build_router_chain()


def route_question(state: GraphState) -> GraphState:
    question = state["question"]
    logger.info(f"[router] Routing question: {question!r}")

    try:
        result = _router_chain.invoke({"question": question})
        route = result.datasource
        logger.info(f"[router] -> '{route}' ({result.reasoning})")
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[router] LLM routing failed, defaulting to 'vectorstore': {exc}")
        route = "vectorstore"

    return {**state, "route": route}


def decide_route(state: GraphState) -> str:
    """Conditional-edge function: reads the route already written to state."""
    return state.get("route") or "vectorstore"

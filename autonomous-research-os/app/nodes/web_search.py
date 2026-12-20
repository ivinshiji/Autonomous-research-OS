"""External search fallback node: arXiv + Tavily, used when local paper
retrieval cannot provide sufficient grounded context."""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from app.config import logger, settings
from app.state import GraphState


def _arxiv_search(query: str, max_results: int = 3) -> List[Document]:
    try:
        import arxiv
    except ImportError:
        logger.warning("[web_search] `arxiv` package not installed, skipping arXiv search")
        return []

    docs: List[Document] = []
    try:
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        for i, result in enumerate(client.results(search)):
            content = f"{result.title}\n\n{result.summary}"
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": f"arxiv_{result.get_short_id()}",
                        "paper": result.title,
                        "url": result.entry_id,
                        "origin": "web_search",
                    },
                )
            )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[web_search] arXiv search failed: {exc}")
    return docs


def _tavily_search(query: str, max_results: int = 3) -> List[Document]:
    if not settings.tavily_api_key:
        logger.warning("[web_search] TAVILY_API_KEY not set, skipping Tavily search")
        return []

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        tool = TavilySearchResults(max_results=max_results, api_key=settings.tavily_api_key)
        raw_results = tool.invoke({"query": query})
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[web_search] Tavily search failed: {exc}")
        return []

    docs: List[Document] = []
    for i, r in enumerate(raw_results or []):
        content = r.get("content", "")
        url = r.get("url", f"tavily_result_{i}")
        docs.append(
            Document(
                page_content=content,
                metadata={"source": f"web_{i}", "url": url, "origin": "web_search"},
            )
        )
    return docs


def web_search(state: GraphState) -> GraphState:
    question = state["question"]
    logger.info(f"[web_search] Fetching external context for: {question!r}")

    new_docs = _arxiv_search(question) + _tavily_search(question)
    logger.info(f"[web_search] Retrieved {len(new_docs)} external documents")

    existing_docs = state.get("documents", [])
    return {
        **state,
        "documents": existing_docs + new_docs,
        "web_search_needed": False,  # we've already corrected via external search
    }

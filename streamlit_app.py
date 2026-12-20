"""
Streamlit front-end for Autonomous Research OS.

Run with:
    streamlit run streamlit_app.py

Upload PDFs, build the hybrid (FAISS + BM25) index, then chat with your papers.
Every answer shows how the corrective pipeline got there: the route taken,
retrieval confidence, the hallucination grade and the source chunks cited.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from app.config import settings
from app.graph import compile_app, run_query
from app.ingest import ingest_papers_dir
from app.retriever import build_hybrid_retriever, build_hybrid_retriever_from_disk

st.set_page_config(page_title="Autonomous Research OS", page_icon="📚", layout="wide")

PAPERS_DIR = Path(settings.papers_dir)
INDEX_DIR = Path(settings.vectorstore_dir) / "faiss_index"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Pipeline (cached so the graph and index load once per session)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading index and compiling the graph...")
def load_pipeline(index_version: int):
    """Load the persisted index and compile the LangGraph app.
    `index_version` busts the cache after a re-index."""
    chunks = ingest_papers_dir(PAPERS_DIR)
    retriever = build_hybrid_retriever_from_disk(chunks)
    return compile_app(retriever, checkpointer=MemorySaver()), len(chunks)


def build_index() -> int:
    chunks = ingest_papers_dir(PAPERS_DIR)
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded PDFs.")
    build_hybrid_retriever(chunks)  # builds and persists the vector store
    return len(chunks)


def index_exists() -> bool:
    return settings.vector_store != "faiss" or INDEX_DIR.exists()


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("index_version", 0)


# --------------------------------------------------------------------------- #
# Sidebar: papers + indexing
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("📄 Papers")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploads:
        for f in uploads:
            (PAPERS_DIR / Path(f.name).name).write_bytes(f.getbuffer())
        st.caption(f"Saved {len(uploads)} file(s) to {PAPERS_DIR}")

    papers = sorted(p.name for p in PAPERS_DIR.glob("*.pdf"))
    if papers:
        st.markdown("**In your library:**")
        for name in papers:
            st.markdown(f"- {name}")
    else:
        st.info("Upload at least one PDF to get started.")

    if st.button("Build / rebuild index", type="primary", disabled=not papers, use_container_width=True):
        with st.spinner("Chunking, embedding and indexing..."):
            try:
                n = build_index()
                st.session_state.index_version += 1
                st.success(f"Indexed {n} chunks.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Indexing failed: {exc}")

    st.divider()
    st.caption(
        f"LLM: **{settings.llm_provider}** · Embeddings: **{settings.embedding_provider}** · "
        f"Vector store: **{settings.vector_store}**"
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# --------------------------------------------------------------------------- #
# Main: chat
# --------------------------------------------------------------------------- #
st.title("📚 Autonomous Research OS")
st.caption(
    "Corrective RAG over your papers: hybrid FAISS + BM25 retrieval, relevance grading, "
    "query rewriting, arXiv fallback and a hallucination check on every answer."
)


def render_trace(meta: dict) -> None:
    """Per-answer transparency panel."""
    scores = meta.get("scores", {})
    conf = scores.get("retrieval_confidence")
    grade = scores.get("hallucination_grade", "n/a")
    c1, c2, c3 = st.columns(3)
    c1.metric("Route", meta.get("route") or "n/a")
    c2.metric("Retrieval confidence", f"{conf:.0%}" if isinstance(conf, (int, float)) else "n/a")
    c3.metric("Hallucination check", "✅ grounded" if grade == "grounded" else ("⚠️ " + grade if grade != "n/a" else "n/a"))
    with st.expander("Sources and grader details"):
        cites = meta.get("citations") or []
        st.markdown("**Cited chunks:** " + (", ".join(f"`{c}`" for c in cites) if cites else "none"))
        if meta.get("rewritten") and meta["rewritten"] != meta.get("asked"):
            st.markdown(f"**Query rewritten to:** {meta['rewritten']}")
        st.json(scores)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            render_trace(msg["meta"])

if not index_exists():
    st.info("Upload PDFs and click **Build / rebuild index** in the sidebar to start.")
    st.stop()

question = st.chat_input("Ask a question about your papers...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Routing, retrieving, grading and checking..."):
            try:
                app, _ = load_pipeline(st.session_state.index_version)
                result = run_query(app, question, thread_id=st.session_state.thread_id)
                answer = result.get("generation") or "_No answer was produced._"
                meta = {
                    "route": result.get("route"),
                    "scores": dict(result.get("evaluation_scores", {})),
                    "citations": result.get("citations", []),
                    "asked": question,
                    "rewritten": result.get("question"),
                }
            except Exception as exc:  # noqa: BLE001
                answer, meta = f"⚠️ Something went wrong: `{exc}`", None
        st.markdown(answer)
        if meta:
            render_trace(meta)

    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})

"""
Hybrid retrieval layer: dense vector search (FAISS / Chroma / Qdrant) fused
with sparse BM25 lexical search via Reciprocal Rank Fusion (RRF).

RRF is implemented manually (rather than relying purely on
`EnsembleRetriever`'s default weighting) so the fusion formula and its
constant `k` are explicit and tunable, and so we can return diagnostic rank
info if needed for evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.chains import get_embeddings
from app.config import logger, settings


class HybridRetriever(BaseRetriever):
    """A retriever that fuses dense + BM25 rankings via Reciprocal Rank Fusion."""

    vector_retriever: BaseRetriever
    bm25_retriever: BM25Retriever
    k: int = 6
    rrf_k: int = 60  # RRF smoothing constant (standard default from literature)

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        return reciprocal_rank_fusion(
            query=query,
            vector_retriever=self.vector_retriever,
            bm25_retriever=self.bm25_retriever,
            k=self.k,
            rrf_k=self.rrf_k,
        )


def reciprocal_rank_fusion(
    query: str,
    vector_retriever: BaseRetriever,
    bm25_retriever: BM25Retriever,
    k: int = 6,
    rrf_k: int = 60,
) -> List[Document]:
    """
    Combine two ranked document lists using RRF:
        score(d) = sum_over_lists( 1 / (rrf_k + rank_in_list(d)) )

    Documents are de-duplicated by their `source` metadata (stable chunk id).
    """
    dense_docs = vector_retriever.invoke(query)
    sparse_docs = bm25_retriever.invoke(query)

    fused_scores: Dict[str, float] = {}
    doc_lookup: Dict[str, Document] = {}

    for ranked_list in (dense_docs, sparse_docs):
        for rank, doc in enumerate(ranked_list):
            doc_id = doc.metadata.get("source", doc.page_content[:50])
            doc_lookup[doc_id] = doc
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked_ids = sorted(fused_scores, key=lambda d: fused_scores[d], reverse=True)
    return [doc_lookup[doc_id] for doc_id in ranked_ids[:k]]


def build_vector_store(chunks: List[Document], persist_dir: Optional[Path] = None):
    """Build (and persist) the configured vector store from document chunks."""
    persist_dir = Path(persist_dir or settings.vectorstore_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()

    if settings.vector_store == "faiss":
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_documents(chunks, embeddings)
        store.save_local(str(persist_dir / "faiss_index"))
        logger.info(f"FAISS index built and saved to {persist_dir / 'faiss_index'}")
        return store

    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma

        store = Chroma.from_documents(
            chunks, embeddings, persist_directory=str(persist_dir / "chroma_index")
        )
        logger.info(f"Chroma index built and persisted to {persist_dir / 'chroma_index'}")
        return store

    if settings.vector_store == "qdrant":
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        store = QdrantVectorStore.from_documents(
            chunks,
            embeddings,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            collection_name="research_os",
        )
        logger.info("Qdrant collection 'research_os' built")
        return store

    raise ValueError(f"Unknown VECTOR_STORE: {settings.vector_store}")


def load_vector_store(persist_dir: Optional[Path] = None):
    """Load a previously persisted vector store back into memory."""
    persist_dir = Path(persist_dir or settings.vectorstore_dir)
    embeddings = get_embeddings()

    if settings.vector_store == "faiss":
        from langchain_community.vectorstores import FAISS

        return FAISS.load_local(
            str(persist_dir / "faiss_index"), embeddings, allow_dangerous_deserialization=True
        )

    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma

        return Chroma(persist_directory=str(persist_dir / "chroma_index"), embedding_function=embeddings)

    if settings.vector_store == "qdrant":
        from langchain_qdrant import QdrantVectorStore

        return QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name="research_os",
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )

    raise ValueError(f"Unknown VECTOR_STORE: {settings.vector_store}")


def build_hybrid_retriever(chunks: List[Document], vector_store=None, k: Optional[int] = None) -> HybridRetriever:
    """Construct the hybrid (dense + BM25) retriever from a chunk set and a
    (optionally pre-built) vector store."""
    k = k or settings.retrieval_k
    vector_store = vector_store or build_vector_store(chunks)

    vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k

    return HybridRetriever(vector_retriever=vector_retriever, bm25_retriever=bm25_retriever, k=k)


def build_hybrid_retriever_from_disk(chunks: List[Document], k: Optional[int] = None) -> HybridRetriever:
    """Convenience wrapper: load a persisted vector store from disk and pair
    it with a freshly-built BM25 index over the same chunk set (BM25 indices
    are cheap to rebuild in-memory and are not persisted separately)."""
    vector_store = load_vector_store()
    return build_hybrid_retriever(chunks, vector_store=vector_store, k=k)

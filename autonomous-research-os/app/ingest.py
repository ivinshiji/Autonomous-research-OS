"""
PDF ingestion: load research papers, chunk them, tag each chunk with a stable
source id (used later for citations), and build/persist the vector index.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

from app.config import logger, settings


def _stable_source_id(paper_stem: str, page: int, chunk_idx: int) -> str:
    """Deterministic, human-readable chunk id used for inline citations."""
    return f"{paper_stem}_p{page}_c{chunk_idx}"


def load_pdf(path: Path) -> List[Document]:
    """Load a single PDF into per-page LangChain Documents."""
    logger.info(f"Loading PDF: {path.name}")
    loader = PyPDFLoader(str(path))
    return loader.load()


def chunk_documents(
    docs: List[Document],
    paper_stem: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Split page-level documents into retrieval-sized chunks using a recursive
    character splitter tuned for prose/academic text, then stamp each chunk
    with metadata needed for citation and hybrid search.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Document] = []
    for page_doc in docs:
        page_number = page_doc.metadata.get("page", 0) + 1
        sub_chunks = splitter.split_text(page_doc.page_content)
        for i, text in enumerate(sub_chunks):
            source_id = _stable_source_id(paper_stem, page_number, i)
            chunks.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_id,
                        "paper": paper_stem,
                        "page": page_number,
                        "chunk_index": i,
                    },
                )
            )
    logger.info(f"Chunked '{paper_stem}' into {len(chunks)} chunks")
    return chunks


def chunk_markdown(md_text: str, paper_stem: str) -> List[Document]:
    """Alternative chunking path for Markdown-formatted paper exports
    (e.g. papers pre-converted from LaTeX/HTML), splitting on header
    hierarchy first, then recursively within sections."""
    headers_to_split_on = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    header_chunks = md_splitter.split_text(md_text)

    recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    final_chunks: List[Document] = []
    for i, doc in enumerate(recursive_splitter.split_documents(header_chunks)):
        source_id = _stable_source_id(paper_stem, 0, i)
        doc.metadata.update({"source": source_id, "paper": paper_stem, "page": 0, "chunk_index": i})
        final_chunks.append(doc)
    return final_chunks


def ingest_papers_dir(papers_dir: Path | None = None) -> List[Document]:
    """Ingest every PDF in `papers_dir`, returning a flat list of chunked
    Documents ready for indexing."""
    papers_dir = papers_dir or settings.papers_dir
    papers_dir = Path(papers_dir)
    if not papers_dir.exists():
        raise FileNotFoundError(f"Papers directory not found: {papers_dir}")

    pdf_paths = sorted(papers_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {papers_dir}")

    all_chunks: List[Document] = []
    for pdf_path in pdf_paths:
        paper_stem = _slugify(pdf_path.stem)
        page_docs = load_pdf(pdf_path)
        all_chunks.extend(chunk_documents(page_docs, paper_stem))

    logger.info(f"Ingested {len(pdf_paths)} paper(s) -> {len(all_chunks)} total chunks")
    return all_chunks


def _slugify(name: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()
    # Guarantee stability/uniqueness even for very long/odd filenames
    if len(slug) > 40:
        slug = slug[:40] + "_" + hashlib.md5(name.encode()).hexdigest()[:6]
    return slug

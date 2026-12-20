"""
Central configuration for Autonomous Research OS.

All environment-driven settings are validated here via pydantic-settings so
the rest of the codebase can import a single, typed `settings` object instead
of scattering `os.getenv` calls (and silent typos) across modules.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM provider selection ---
    llm_provider: Literal["openai", "google", "groq"] = Field(default="groq", alias="LLM_PROVIDER")

    # --- Embeddings (local = free Sentence-Transformers model, no API key needed) ---
    embedding_provider: Literal["local", "openai", "google"] = Field(default="local", alias="EMBEDDING_PROVIDER")
    local_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="LOCAL_EMBEDDING_MODEL")

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4o-mini", alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")

    google_api_key: Optional[str] = Field(default=None, alias="GOOGLE_API_KEY")
    google_chat_model: str = Field(default="gemini-1.5-pro", alias="GOOGLE_CHAT_MODEL")

    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    groq_chat_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_CHAT_MODEL")

    # --- External search ---
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")

    # --- Vector store ---
    vector_store: Literal["faiss", "chroma", "qdrant"] = Field(default="faiss", alias="VECTOR_STORE")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: Optional[str] = Field(default=None, alias="QDRANT_API_KEY")

    # --- Paths ---
    vectorstore_dir: Path = Field(default=Path("./vectorstore"), alias="VECTORSTORE_DIR")
    papers_dir: Path = Field(default=Path("./data/papers"), alias="PAPERS_DIR")

    # --- Graph behavior ---
    max_corrective_iterations: int = Field(default=3, alias="MAX_CORRECTIVE_ITERATIONS")
    retrieval_k: int = Field(default=6, alias="RETRIEVAL_K")


settings = Settings()


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a shared, structured logger for the whole application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("research_os")


logger = configure_logging()

"""Centralized configuration loaded from .env with strict typing."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM Provider ---
    llm_provider: Literal["openai", "gemini", "ollama"] = "gemini"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    gemini_api_key: str = "AIzaSyArp9ou7yIAba5C0ljG4EzQwxpyHy3uKw8"
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # --- Embedding ---
    embedding_model: str = "all-MiniLM-L6-v2"

    # --- Retrieval ---
    top_k: int = 10
    chunk_size: int = 800
    chunk_overlap: int = 200
    rrf_k: int = 60

    # --- Agent ---
    max_iterations: int = 2

    # --- Performance Toggles ---
    enable_reranker: bool = True       # BGE cross-encoder (set False to save 2-8s on CPU)
    enable_conflict_check: bool = True # Cross-doc conflict detection (set False to save 1 LLM call)
    time_budget_seconds: float = 30.0  # Hard cap — forces synthesis after this

    # --- Paths ---
    data_dir: Path = Path("./data")
    index_dir: Path = Path("./index_store")

    @property
    def active_model_name(self) -> str:
        mapping = {
            "openai": self.openai_model,
            "gemini": self.gemini_model,
            "ollama": self.ollama_model,
        }
        return mapping[self.llm_provider]


settings = Settings()

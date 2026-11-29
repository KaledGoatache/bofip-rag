"""Central configuration, read from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))

    llm_backend: str = field(default_factory=lambda: _env("LLM_BACKEND", "ollama"))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:7b-instruct"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", ""))

    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))

    embed_backend: str = field(default_factory=lambda: _env("EMBED_BACKEND", "st"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-base"))
    rerank_backend: str = field(default_factory=lambda: _env("RERANK_BACKEND", "st"))
    rerank_model: str = field(
        default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    )

    price_in_per_mtok: float = field(default_factory=lambda: float(_env("PRICE_IN_PER_MTOK", "0")))
    price_out_per_mtok: float = field(default_factory=lambda: float(_env("PRICE_OUT_PER_MTOK", "0")))

    # Retrieval defaults
    bm25_k: int = 30
    dense_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_k: int = 6
    # Agent
    max_agent_steps: int = 4

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def docs_path(self) -> Path:
        return self.data_dir / "docs.parquet"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.parquet"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def generator_model_name(self) -> str:
        return self.openai_model if self.llm_backend == "openai" else self.llm_model


settings = Settings()

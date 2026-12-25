"""Application configuration loaded from environment variables."""
from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Zero-cost LLM provider settings
    llm_provider: str = Field(default="auto", description="auto | ollama | groq | fallback")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5:3b")
    ollama_embed_model: str = Field(default="bge-m3")
    ollama_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0)

    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-20b")
    groq_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)

    # Orchestration & safety limits
    confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    max_revisions: int = Field(default=2, ge=0, le=5)
    max_agent_calls: int = Field(default=16, ge=4, le=40)
    max_tool_calls: int = Field(default=28, ge=4, le=80)
    max_human_change_rounds: int = Field(default=3, ge=1, le=6)
    tool_timeout_seconds: float = Field(default=8.0, ge=1.0, le=60.0)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_retries: int = Field(default=2, ge=0, le=4)

    # Storage paths
    database_path: str = Field(default="data/research_review.db")
    kb_pdf_dir: str = Field(default="knowledge_base/pdfs")
    kb_index_path: str = Field(default="knowledge_base/index/kb_index.json")
    chroma_persist_dir: str = Field(default="knowledge_base/chroma_db")
    rrf_k: int = Field(default=60, ge=1, le=200)
    hybrid_enabled: bool = Field(default=True)
    reports_output_dir: str = Field(default="outputs/reports")

    # Optional local/deployment security controls (loopback-only by default when empty)
    app_api_key: str = Field(default="")
    app_passcode: str = Field(default="")
    cors_origins: str = Field(
        default="http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8501,http://localhost:8501"
    )
    max_active_runs: int = Field(default=5, ge=1, le=50)
    rate_limit_per_minute: int = Field(default=20, ge=1, le=300)

    # App metadata
    app_title: str = "Multi-Agent AI Research Review System (MCP)"
    app_version: str = "1.0.0"

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (BASE_DIR / p).resolve()

    @property
    def db_file(self) -> Path:
        p = self.resolve_path(self.database_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def pdf_dir(self) -> Path:
        p = self.resolve_path(self.kb_pdf_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def index_file(self) -> Path:
        p = self.resolve_path(self.kb_index_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def chroma_dir(self) -> Path:
        p = self.resolve_path(self.chroma_persist_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_dir(self) -> Path:
        p = self.resolve_path(self.reports_output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()

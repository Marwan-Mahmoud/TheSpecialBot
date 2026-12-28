"""Central application configuration.

Sensitive values are read from environment variables (optionally populated by
``.env``). No credentials are stored in source files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "data" / "datasets"
WORKING_DIR = PROJECT_ROOT / "data" / "working"
DOCUMENT_FILENAMES = (
    "competitions_docs.jsonl",
    "clubs_docs.jsonl",
    "national_teams_docs.jsonl",
    "players_docs.jsonl",
    "coaches_docs.jsonl",
    "seasons_docs.jsonl",
    "trophies_docs.jsonl",
    "games_docs.jsonl",
)


def _as_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {key} must be an integer.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {key} must be greater than zero.")
    return value


@dataclass(frozen=True)
class Settings:
    # LLM / provider
    llm_api_key: str | None
    llm_model_id: str
    llm_base_url: str

    # External search
    tavily_api_key: str | None

    # LangSmith
    langsmith_tracing: bool
    langsmith_api_key: str | None
    langsmith_project: str
    langsmith_endpoint: str

    # Optional prepared-artifact source for hosted deployments.
    # Expected repository layout:
        # data/working/football.db
        # data/working/documents/*.jsonl
        # data/working/chroma_db/**
    prepared_artifacts_repo_id: str | None
    hf_token: str | None

    # Retrieval settings
    use_reranker: bool
    top_k: int
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    chroma_collection_name: str = "football_events"
    chroma_similarity_metric: str = "cosine"
    chroma_k: int = 30
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    bm25_people_k: int = 15
    bm25_teams_k: int = 5
    bm25_games_k: int = 15
    bm25_competitions_history_k: int = 15
    bm25_people_params: dict[str, float] = field(
        default_factory=lambda: {"k1": 1.5, "b": 0.2}
    )
    bm25_teams_params: dict[str, float] = field(
        default_factory=lambda: {"k1": 1.5, "b": 0.2}
    )
    bm25_games_params: dict[str, float] = field(
        default_factory=lambda: {"k1": 1.5, "b": 0.2}
    )
    bm25_competitions_history_params: dict[str, float] = field(
        default_factory=lambda: {"k1": 1.5, "b": 0.2}
    )
    ensemble_weights: tuple[float, ...] = (0.25, 0.25, 0.15, 0.10, 0.25)
    ensemble_c: int = 60
    embedding_batch_size: int = 128

    # SQL safeguards
    sql_max_execution_time: int = 5
    sql_max_rows: int = 100
    sql_max_cell_length: int = 500
    sql_max_columns: int = 15
    sqlite_connect_timeout: int = 5

    # Agent safeguards
    tool_call_limit: int = 20
    recursion_limit: int = 40

    # Conversation summarization
    summarization_trigger_messages: int = 20
    summarization_keep_messages: int = 6

    # Filesystem locations
    project_root: Path = PROJECT_ROOT
    datasets_dir: Path = DATASETS_DIR
    working_dir: Path = WORKING_DIR

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env

        return cls(
            llm_api_key=values.get("LLM_API_KEY") or None,
            llm_model_id=values.get("LLM_MODEL_ID", "qwen/qwen4-35b-a3b"),
            llm_base_url=values.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            tavily_api_key=values.get("TAVILY_API_KEY") or None,
            langsmith_tracing=_as_bool(values.get("LANGSMITH_TRACING"), False),
            langsmith_api_key=values.get("LANGSMITH_API_KEY") or None,
            langsmith_project=values.get("LANGSMITH_PROJECT", "thespecialbot"),
            langsmith_endpoint=values.get(
                "LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com"
            ),
            prepared_artifacts_repo_id=values.get("PREPARED_ARTIFACTS_REPO_ID") or None,
            hf_token=values.get("HF_TOKEN") or None,
            use_reranker=_as_bool(values.get("USE_RERANKER"), True),
            top_k=_as_int(values, "TOP_K", 10),
            sql_max_execution_time=_as_int(values, "SQL_MAX_EXECUTION_TIME", 5),
            sql_max_rows=_as_int(values, "SQL_MAX_ROWS", 100),
            sql_max_cell_length=_as_int(values, "SQL_MAX_CELL_LENGTH", 500),
            sql_max_columns=_as_int(values, "SQL_MAX_COLUMNS", 15),
            tool_call_limit=_as_int(values, "TOOL_CALL_LIMIT", 20),
            recursion_limit=_as_int(values, "RECURSION_LIMIT", 40),
            summarization_trigger_messages=_as_int(
                values, "SUMMARIZATION_TRIGGER_MESSAGES", 20
            ),
            summarization_keep_messages=_as_int(
                values, "SUMMARIZATION_KEEP_MESSAGES", 6
            ),
        )

    @property
    def database_path(self) -> Path:
        return self.working_dir / "football.db"

    @property
    def documents_dir(self) -> Path:
        return self.working_dir / "documents"

    @property
    def chroma_dir(self) -> Path:
        return self.working_dir / "chroma_db"


def get_settings() -> Settings:
    """Load ``.env`` when present and return the current settings."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings.from_env()


def validate_runtime_credentials(settings: Settings) -> None:
    missing = []
    if not settings.llm_api_key:
        missing.append("LLM_API_KEY")
    if not settings.tavily_api_key:
        missing.append("TAVILY_API_KEY")
    if settings.langsmith_tracing and not settings.langsmith_api_key:
        missing.append("LANGSMITH_API_KEY (required when LANGSMITH_TRACING=true)")
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing required configuration: {joined}. "
            "Copy .env.example to .env and provide your own credentials."
        )

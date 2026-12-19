"""Optional LangSmith tracing configuration."""

from __future__ import annotations

import os

from thespecialbot.config import Settings, get_settings


def configure_observability(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    if settings.langsmith_tracing and settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key

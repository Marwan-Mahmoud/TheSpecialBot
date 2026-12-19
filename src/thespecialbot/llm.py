"""ChatOpenAI initialization."""

from __future__ import annotations

from thespecialbot.config import Settings, get_settings


def create_llm(settings: Settings | None = None):
    from langchain_openai import ChatOpenAI

    settings = settings or get_settings()
    if not settings.llm_api_key:
        raise RuntimeError(
            "LLM_API_KEY is missing. Set it in your environment or .env file."
        )
    return ChatOpenAI(
        model=settings.llm_model_id,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )

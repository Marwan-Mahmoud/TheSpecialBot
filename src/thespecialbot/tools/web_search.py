"""Tavily web-search tool configuration."""

from __future__ import annotations

from thespecialbot.config import Settings, get_settings


def create_web_search_tool(settings: Settings | None = None):
    from langchain_tavily import TavilySearch

    settings = settings or get_settings()
    if not settings.tavily_api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is missing. Set it in your environment or .env file."
        )
    return TavilySearch(
        max_results=3,
        topic="general",
        search_depth="basic",
        tavily_api_key=settings.tavily_api_key,
    )

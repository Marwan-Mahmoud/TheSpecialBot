"""BM25 tokenization and specialized retrievers."""

from __future__ import annotations

import re
import unicodedata

from thespecialbot.config import Settings


def tokenize(text: str) -> list[str]:
    """Casefold, remove accents, tokenize words, then append adjacent bigrams."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(
        character for character in text if not unicodedata.combining(character)
    )
    tokens = re.findall(r"\b\w+\b", text)
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def create_bm25_retrievers(document_groups: dict[str, list], settings: Settings):
    """Create in-memory BM25 retrievers from the persisted JSONL documents."""
    from langchain_community.retrievers import BM25Retriever

    # Preserve the original logical groupings and order.
    people_docs = document_groups["players"] + document_groups["coaches"]
    teams_docs = document_groups["clubs"] + document_groups["national_teams"]
    competitions_history_docs = (
        document_groups["competitions"]
        + document_groups["seasons"]
        + document_groups["trophies"]
    )
    games_docs = document_groups["games"]

    return {
        "people": BM25Retriever.from_documents(
            people_docs,
            k=settings.bm25_people_k,
            preprocess_func=tokenize,
            bm25_params=settings.bm25_people_params
        ),
        "teams": BM25Retriever.from_documents(
            teams_docs,
            k=settings.bm25_teams_k,
            preprocess_func=tokenize,
            bm25_params=settings.bm25_teams_params
        ),
        "games": BM25Retriever.from_documents(
            games_docs,
            k=settings.bm25_games_k,
            preprocess_func=tokenize,
            bm25_params=settings.bm25_games_params
        ),
        "competitions_history": BM25Retriever.from_documents(
            competitions_history_docs,
            k=settings.bm25_competitions_history_k,
            preprocess_func=tokenize,
            bm25_params=settings.bm25_competitions_history_params
        ),
    }

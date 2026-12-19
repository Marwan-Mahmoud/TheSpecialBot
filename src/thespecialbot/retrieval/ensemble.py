"""Combine specialized BM25 retrievers with the Chroma retriever."""

from __future__ import annotations

from thespecialbot.config import Settings


def create_ensemble_retriever(bm25_retrievers: dict, chroma_retriever, settings: Settings):
    from langchain_classic.retrievers import EnsembleRetriever

    return EnsembleRetriever(
        retrievers=[
            bm25_retrievers["people"],
            bm25_retrievers["teams"],
            bm25_retrievers["competitions_history"],
            bm25_retrievers["games"],
            chroma_retriever,
        ],
        weights=list(settings.ensemble_weights),
        c=settings.ensemble_c,
    )

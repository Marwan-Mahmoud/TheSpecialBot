"""Custom BGE embeddings."""

from __future__ import annotations

from thespecialbot.config import Settings


def create_embeddings(settings: Settings):
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class BGEEmbeddings(HuggingFaceEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return super().embed_query(settings.embedding_query_instruction + text)

    return BGEEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": device},
        encode_kwargs={
            "batch_size": settings.embedding_batch_size,
            "normalize_embeddings": True,
        },
    )

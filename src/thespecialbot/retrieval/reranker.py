"""Optional BGE cross-encoder reranker and TopK fallback."""

from __future__ import annotations

from thespecialbot.config import Settings


def create_compressor(settings: Settings):
    from langchain_core.documents import BaseDocumentCompressor

    class TopKCompressor(BaseDocumentCompressor):
        top_k: int = settings.top_k

        def compress_documents(self, documents, query, callbacks=None):
            return documents[: self.top_k]

    if settings.use_reranker:
        import torch
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder
        from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cross_encoder = HuggingFaceCrossEncoder(
            model_name=settings.reranker_model,
            model_kwargs={"device": device},
        )
        return CrossEncoderReranker(model=cross_encoder, top_n=settings.top_k)

    return TopKCompressor(top_k=settings.top_k)

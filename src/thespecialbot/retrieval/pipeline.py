"""Assemble the runtime retrieval pipeline from prepared artifacts."""

from __future__ import annotations

from dataclasses import dataclass

from thespecialbot.config import Settings
from thespecialbot.documents.serialization import load_document_groups
from thespecialbot.retrieval.bm25 import create_bm25_retrievers
from thespecialbot.retrieval.embeddings import create_embeddings
from thespecialbot.retrieval.ensemble import create_ensemble_retriever
from thespecialbot.retrieval.reranker import create_compressor
from thespecialbot.retrieval.vector_store import load_vector_store


@dataclass
class RetrievalComponents:
    document_groups: dict[str, list]
    bm25_retrievers: dict
    embeddings: object
    vector_store: object
    chroma_retriever: object
    ensemble_retriever: object
    compressor: object
    retriever: object


def load_retrieval_pipeline(settings: Settings) -> RetrievalComponents:
    """Load JSONL docs and the persisted Chroma index; never rebuild Chroma."""
    from langchain_classic.retrievers import ContextualCompressionRetriever

    document_groups = load_document_groups(settings.documents_dir)
    bm25_retrievers = create_bm25_retrievers(document_groups, settings)
    embeddings = create_embeddings(settings)
    vector_store = load_vector_store(embeddings, settings)
    expected_vector_documents = (
        document_groups["players"]
        + document_groups["coaches"]
        + document_groups["clubs"]
        + document_groups["national_teams"]
        + document_groups["games"]
        + document_groups["competitions"]
        + document_groups["seasons"]
        + document_groups["trophies"]
    )
    actual_vector_count = vector_store._collection.count()
    if actual_vector_count != len(expected_vector_documents):
        raise RuntimeError(
            "The persisted Chroma collection does not match the loaded JSONL document "
            f"set (index={actual_vector_count}, JSONL={len(expected_vector_documents)}). "
            "Rebuild the prepared artifacts with `python scripts/prepare_data.py`."
        )
    chroma_retriever = vector_store.as_retriever(
        search_kwargs={"k": settings.chroma_k}
    )
    ensemble_retriever = create_ensemble_retriever(
        bm25_retrievers, chroma_retriever, settings
    )
    compressor = create_compressor(settings)
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever,
    )

    return RetrievalComponents(
        document_groups=document_groups,
        bm25_retrievers=bm25_retrievers,
        embeddings=embeddings,
        vector_store=vector_store,
        chroma_retriever=chroma_retriever,
        ensemble_retriever=ensemble_retriever,
        compressor=compressor,
        retriever=retriever,
    )

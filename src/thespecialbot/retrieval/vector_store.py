"""Create the persisted Chroma index during preparation and load it at runtime."""

from __future__ import annotations

import shutil
from pathlib import Path

from thespecialbot.config import Settings


VECTOR_BATCH_SIZE = 1024


def build_vector_store(documents: list, embeddings, settings: Settings):
    """Recreate the persisted Chroma collection from all prepared documents."""
    from tqdm.auto import tqdm
    from langchain_chroma import Chroma

    doc_ids = [str(doc.id) if doc.id is not None else None for doc in documents]
    if any(doc_id is None for doc_id in doc_ids):
        raise ValueError("Some documents are missing IDs.")
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Document IDs must be unique.")

    persist_directory = settings.chroma_dir
    if persist_directory.exists():
        shutil.rmtree(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
        collection_metadata={"hnsw:space": settings.chroma_similarity_metric},
    )

    for start in tqdm(
        range(0, len(documents), VECTOR_BATCH_SIZE),
        desc="Indexing documents",
        unit="batch",
    ):
        batch = documents[start : start + VECTOR_BATCH_SIZE]
        vector_store.add_documents(
            documents=batch,
            ids=[str(doc.id) for doc in batch],
        )

    indexed_count = vector_store._collection.count()
    if indexed_count != len(documents):
        raise RuntimeError(
            f"Chroma indexed {indexed_count} documents; expected {len(documents)}."
        )
    print(f"Indexed documents: {indexed_count:,}")
    return vector_store


def load_vector_store(embeddings, settings: Settings):
    """Open the existing Chroma collection without building or modifying it."""
    from langchain_chroma import Chroma

    if not settings.chroma_dir.is_dir():
        raise FileNotFoundError(
            f"Persisted Chroma index not found at {settings.chroma_dir}. "
            "Run `python scripts/prepare_data.py` to build prepared artifacts."
        )
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
    )

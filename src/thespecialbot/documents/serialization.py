"""JSONL serialization and loading for LangChain Document objects."""

from __future__ import annotations

import json
from pathlib import Path

from thespecialbot.config import DOCUMENT_FILENAMES


def _document_class():
    from langchain_core.documents import Document

    return Document


def save_documents(documents: list, file_path: str | Path) -> None:
    """Write one JSON object per line, preserving document id/content/metadata."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        for doc in documents:
            json.dump(
                {
                    "id": doc.id,
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                },
                file,
                ensure_ascii=False,
            )
            file.write("\n")


def load_documents(file_path: str | Path) -> list:
    Document = _document_class()
    documents = []
    with Path(file_path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL in {file_path} at line {line_number}: {exc}"
                ) from exc
            documents.append(
                Document(
                    id=data["id"],
                    page_content=data["page_content"],
                    metadata=data["metadata"],
                )
            )
    return documents


def load_document_groups(documents_dir: str | Path) -> dict[str, list]:
    """Load the eight expected JSONL document files by entity category."""
    documents_dir = Path(documents_dir)
    return {
        filename.removesuffix("_docs.jsonl"): load_documents(documents_dir / filename)
        for filename in DOCUMENT_FILENAMES
    }

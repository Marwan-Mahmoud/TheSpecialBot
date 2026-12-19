#!/usr/bin/env python
"""Run the explicit data preparation pipeline and build all runtime artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thespecialbot.config import get_settings
from thespecialbot.data.loading import load_raw_data
from thespecialbot.data.preprocessing import preprocess_data
from thespecialbot.database.build import create_database, create_indexes
from thespecialbot.documents.generation import generate_all_documents
from thespecialbot.documents.serialization import save_documents
from thespecialbot.retrieval.embeddings import create_embeddings
from thespecialbot.retrieval.vector_store import build_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Explicitly clear data/working before rebuilding it. Without this flag, "
            "the preparation command still replaces generated tables, JSONL files, "
            "and the Chroma collection as part of a complete rebuild."
        ),
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.force and settings.working_dir.exists():
        shutil.rmtree(settings.working_dir)
    settings.working_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading raw datasets...")
    raw_data = load_raw_data(settings)

    print("[2/6] Preprocessing DataFrames...")
    processed_data = preprocess_data(raw_data)

    print("[3/6] Generating and saving JSONL documents...")
    document_groups = generate_all_documents(processed_data)
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    for category, documents in document_groups.items():
        save_documents(documents, settings.documents_dir / f"{category}_docs.jsonl")
        print(f"Saved {len(documents):,} {category} documents.")

    print("[4/6] Creating the SQLite database and indexes...")
    create_database(processed_data.database_tables(), settings=settings)
    create_indexes(settings=settings)

    print("[5/6] Building the persisted Chroma vector store...")
    people_docs = document_groups["players"] + document_groups["coaches"]
    teams_docs = document_groups["clubs"] + document_groups["national_teams"]
    competitions_history_docs = (
        document_groups["competitions"]
        + document_groups["seasons"]
        + document_groups["trophies"]
    )
    all_docs = people_docs + teams_docs + document_groups["games"] + competitions_history_docs
    embeddings = create_embeddings(settings)
    build_vector_store(all_docs, embeddings, settings)

    print("[6/6] Validating prepared artifacts...")
    from thespecialbot.artifacts import validate_prepared_artifacts

    validate_prepared_artifacts(settings)
    print(f"Preparation complete. Runtime artifacts are in {settings.working_dir}.")


if __name__ == "__main__":
    main()

"""Prepared-artifact validation and optional Hugging Face artifact retrieval."""

from __future__ import annotations

from pathlib import Path

from thespecialbot.config import DOCUMENT_FILENAMES, Settings


class PreparedArtifactsError(FileNotFoundError):
    """Raised when application-ready artifacts are missing or incomplete."""


def _missing_artifacts(settings: Settings) -> list[str]:
    missing = []
    if not settings.database_path.is_file():
        missing.append(str(settings.database_path.relative_to(settings.project_root)))
    for filename in DOCUMENT_FILENAMES:
        path = settings.documents_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path.relative_to(settings.project_root)))
    if not settings.chroma_dir.is_dir() or not any(settings.chroma_dir.iterdir()):
        missing.append(str(settings.chroma_dir.relative_to(settings.project_root)))
    return missing


def download_prepared_artifacts(settings: Settings) -> None:
    """Fetch only prepared artifacts from an explicitly configured HF Dataset repo.

    The repository layout must have football.db, documents/*.jsonl, and
    chroma_db/** at its root. This function never downloads source datasets or
    runs preprocessing/index construction.
    """
    if not settings.prepared_artifacts_repo_id:
        return

    from huggingface_hub import snapshot_download

    settings.working_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=settings.prepared_artifacts_repo_id,
        repo_type="dataset",
        local_dir=str(settings.working_dir),
        token=settings.hf_token,
        allow_patterns=[
            "football.db",
            "documents/*.jsonl",
            "chroma_db/**",
        ],
    )

def download_prepared_artifacts(settings: Settings) -> None:
    """Download prepared artifacts from the configured Hugging Face Dataset repo.

    Expected repository layout:
        data/working/football.db
        data/working/documents/*.jsonl
        data/working/chroma_db/**
    """
    if not settings.prepared_artifacts_repo_id:
        return

    from huggingface_hub import snapshot_download

    working_dir_relative = settings.working_dir.relative_to(
        settings.project_root
    ).as_posix()

    snapshot_download(
        repo_id=settings.prepared_artifacts_repo_id,
        repo_type="dataset",
        local_dir=str(settings.project_root),
        token=settings.hf_token,
        allow_patterns=[
            f"{working_dir_relative}/football.db",
            f"{working_dir_relative}/documents/*.jsonl",
            f"{working_dir_relative}/chroma_db/**",
        ],
    )


def validate_prepared_artifacts(settings: Settings) -> None:
    missing = _missing_artifacts(settings)
    if missing and settings.prepared_artifacts_repo_id:
        download_prepared_artifacts(settings)
        missing = _missing_artifacts(settings)
    if missing:
        joined = "\n  - ".join(missing)
        raise PreparedArtifactsError(
            "The application-ready data artifacts are missing or empty:\n"
            f"  - {joined}\n"
            "Prepare them locally with `python scripts/download_data.py` followed by "
            "`python scripts/prepare_data.py`, then place them under data/working. "
            "For a hosted deployment, configure PREPARED_ARTIFACTS_REPO_ID (and "
            "HF_TOKEN for a private Hugging Face Dataset repository) to download "
            "the already-prepared artifacts. The application will not rebuild them."
        )

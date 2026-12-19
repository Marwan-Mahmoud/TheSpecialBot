"""Read-only SQLite connections and SQLAlchemy database setup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from thespecialbot.config import Settings, get_settings


def _readonly_uri(db_path: Path) -> str:
    return f"{db_path.resolve().as_uri()}?mode=ro"


def get_readonly_connection(
    db_path: str | Path | None = None,
    settings: Settings | None = None,
) -> sqlite3.Connection:
    settings = settings or get_settings()
    db_path = Path(db_path) if db_path is not None else settings.database_path
    connection = sqlite3.connect(
        _readonly_uri(db_path), uri=True, timeout=settings.sqlite_connect_timeout
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def get_readonly_engine(
    db_path: str | Path | None = None,
    settings: Settings | None = None,
):
    from sqlalchemy import create_engine

    settings = settings or get_settings()
    db_path = Path(db_path) if db_path is not None else settings.database_path
    db_uri = _readonly_uri(db_path)
    return create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(
            db_uri,
            uri=True,
            timeout=settings.sqlite_connect_timeout,
            check_same_thread=False,
        ),
    )


def create_sql_database(
    db_path: str | Path | None,
    settings: Settings,
):
    from langchain_community.utilities import SQLDatabase

    engine = get_readonly_engine(db_path=db_path, settings=settings)
    return SQLDatabase(engine, sample_rows_in_table_info=2), engine

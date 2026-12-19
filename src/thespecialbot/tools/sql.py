"""SQLAlchemy/LangChain SQL tools with read-only safeguards."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from thespecialbot.config import Settings, get_settings
from thespecialbot.database.connection import get_readonly_connection, get_readonly_engine


TABLE_DESCRIPTIONS = {
    "competitions": "Football competitions, including their names, types, subtypes, and countries.",
    "clubs": "Football clubs, including their country, stadium, coach, and domestic competition.",
    "national_teams": "National teams, their confederations, and FIFA rankings.",
    "transfers": "Player transfer records, including transfer season, origin and destination clubs, and transfer fees.",
    "players": "Player profiles, including nationality, date of birth, preferred foot, positions, current club, and market values.",
    "coaches": "Football managers profiles, including names and nationalities.",
    "seasons": "Historical club-season records, including national titles, domestic cups, European trophies, and coaches.",
    "games": "Match records, including competition, season, date, score, clubs, formations, managers, stadium, attendance, and referee.",
    "game_lineups": "Players participating in matches, including their clubs, positions, shirt numbers, starting/substitute status, and captaincy.",
    "game_events": "Match events, including goals, cards, substitutions, event minutes, involved players, and assists.",
    "trophies": "Trophy and achievement records, including competition, season, winning club or national team, and manager.",
}


def prepare_query(query: str, settings: Settings | None = None) -> str:
    """Accept one SELECT/UNION statement and wrap it in the configured row limit."""
    import sqlglot
    from sqlglot import exp

    settings = settings or get_settings()
    statements = sqlglot.parse(query, read="sqlite")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only one SQL statement is allowed.")

    statement = statements[0]
    if not isinstance(statement, (exp.Select, exp.Union)):
        raise ValueError("Only SELECT queries are allowed.")

    return (
        f"SELECT * FROM ({statement.sql(dialect='sqlite')}) "
        f"AS limited_result LIMIT {settings.sql_max_rows}"
    )


def truncate_value(value, settings: Settings | None = None):
    settings = settings or get_settings()
    if isinstance(value, str) and len(value) > settings.sql_max_cell_length:
        return value[: settings.sql_max_cell_length] + "... [truncated]"
    return value


def execute_readonly_query(
    query: str,
    db_path: str | Path | None = None,
    settings: Settings | None = None,
) -> str:
    """Run the guarded SQL query and return text result."""
    settings = settings or get_settings()
    connection = None
    try:
        safe_query = prepare_query(query, settings)
        connection = get_readonly_connection(db_path=db_path, settings=settings)
        start_time = time.monotonic()

        def progress_handler():
            return int(time.monotonic() - start_time > settings.sql_max_execution_time)

        # SQLite checks elapsed time periodically while executing the statement.
        connection.set_progress_handler(progress_handler, 1000)
        cursor = connection.execute(safe_query)
        columns = [description[0] for description in cursor.description]

        if len(columns) > settings.sql_max_columns:
            raise ValueError(
                f"Query returned {len(columns)} columns. Maximum allowed is "
                f"{settings.sql_max_columns}. Select only the columns you need."
            )

        rows = cursor.fetchall()
        if not rows:
            return "Query executed successfully. No results found."

        output = [
            f"Returned rows: {len(rows)} (maximum: {settings.sql_max_rows})",
            "Columns: " + ", ".join(columns),
            "",
        ]
        for row in rows:
            values = [str(truncate_value(row[column], settings)) for column in columns]
            output.append(" | ".join(values))
        return "\n".join(output)

    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return (
                f"Query exceeded the {settings.sql_max_execution_time}-second "
                "execution limit and was interrupted. Try a more selective query."
            )
        return f"SQL execution error: {exc}"
    except Exception as exc:
        return f"Query rejected or failed: {exc}"
    finally:
        if connection:
            connection.close()


def create_sql_tools(
    llm,
    db_path: str | Path | None = None,
    settings: Settings | None = None,
) -> tuple[list, object]:
    """Create toolkit tools plus the custom list/query tools."""
    from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
    from langchain_community.utilities import SQLDatabase
    from langchain_core.tools import tool

    settings = settings or get_settings()
    engine = get_readonly_engine(db_path=db_path, settings=settings)
    sql_db = SQLDatabase(engine, sample_rows_in_table_info=2)
    sql_toolkit = SQLDatabaseToolkit(db=sql_db, llm=llm)

    @tool
    def sql_db_query(query: str) -> str:
        """Execute a read-only SQL SELECT query against the football database.

        Use this tool for structured data retrieval, filtering,
        aggregations, statistics, and relational queries.
        Results are limited to 100 rows and queries have a 5-second timeout.
        """
        return execute_readonly_query(query, db_path=db_path, settings=settings)

    @tool
    def sql_db_list_tables() -> str:
        """List the available database tables and briefly describe the information stored in each table."""
        return "\n".join(
            f"{table}: {description}"
            for table, description in TABLE_DESCRIPTIONS.items()
        )

    sql_tools = sql_toolkit.get_tools()
    sql_tools = [
        item
        for item in sql_tools
        if item.name != "sql_db_list_tables" and item.name != "sql_db_query"
    ]
    sql_tools.extend([sql_db_list_tables, sql_db_query])
    return sql_tools, engine

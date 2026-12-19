"""Create the SQLite database and indexes during explicit data preparation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from thespecialbot.config import Settings, get_settings


INDEXES = [
    # Competitions
    "CREATE INDEX IF NOT EXISTS idx_competitions_id ON competitions(competition_id)",
    # Clubs
    "CREATE INDEX IF NOT EXISTS idx_clubs_id ON clubs(club_id)",
    "CREATE INDEX IF NOT EXISTS idx_clubs_competition ON clubs(domestic_competition_id)",
    # National teams
    "CREATE INDEX IF NOT EXISTS idx_national_teams_id ON national_teams(national_team_id)",
    # Players
    "CREATE INDEX IF NOT EXISTS idx_players_id ON players(player_id)",
    "CREATE INDEX IF NOT EXISTS idx_players_club ON players(current_club_id)",
    "CREATE INDEX IF NOT EXISTS idx_players_name ON players(name)",
    # Transfers
    "CREATE INDEX IF NOT EXISTS idx_transfers_player ON transfers(player_id)",
    "CREATE INDEX IF NOT EXISTS idx_transfers_from_club ON transfers(from_club_id)",
    "CREATE INDEX IF NOT EXISTS idx_transfers_to_club ON transfers(to_club_id)",
    # Coaches
    "CREATE INDEX IF NOT EXISTS idx_coaches_id ON coaches(id)",
    "CREATE INDEX IF NOT EXISTS idx_coaches_name ON coaches(name)",
    # Seasons
    "CREATE INDEX IF NOT EXISTS idx_seasons_club ON seasons(club)",
    "CREATE INDEX IF NOT EXISTS idx_seasons_season ON seasons(season)",
    # Games
    "CREATE INDEX IF NOT EXISTS idx_games_id ON games(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_games_competition ON games(competition_id)",
    "CREATE INDEX IF NOT EXISTS idx_games_season ON games(season)",
    "CREATE INDEX IF NOT EXISTS idx_games_home_club ON games(home_club_id)",
    "CREATE INDEX IF NOT EXISTS idx_games_away_club ON games(away_club_id)",
    # Lineups
    "CREATE INDEX IF NOT EXISTS idx_lineups_game ON game_lineups(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_lineups_player ON game_lineups(player_id)",
    "CREATE INDEX IF NOT EXISTS idx_lineups_club ON game_lineups(club_id)",
    # Events
    "CREATE INDEX IF NOT EXISTS idx_events_game ON game_events(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_player ON game_events(player_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_type ON game_events(type)",
    # Trophies
    "CREATE INDEX IF NOT EXISTS idx_trophies_club ON trophies(club_id)",
    "CREATE INDEX IF NOT EXISTS idx_trophies_competition ON trophies(competition_id)",
    "CREATE INDEX IF NOT EXISTS idx_trophies_season ON trophies(season)",
]


def create_database(
    dataframes: dict[str, pd.DataFrame],
    db_path: str | Path | None = None,
    settings: Settings | None = None,
) -> Path:
    settings = settings or get_settings()
    db_path = Path(db_path) if db_path is not None else settings.database_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:
        for table_name, dataframe in dataframes.items():
            dataframe.to_sql(
                name=table_name,
                con=connection,
                if_exists="replace",
                index=False,
                chunksize=10_000,
            )
            print(f"Created table '{table_name}': {len(dataframe):,} rows")

    print(f"\nDatabase created at: {db_path}")
    return db_path


def create_indexes(
    db_path: str | Path | None = None,
    settings: Settings | None = None,
) -> None:
    settings = settings or get_settings()
    db_path = Path(db_path) if db_path is not None else settings.database_path
    with sqlite3.connect(db_path) as connection:
        for query in INDEXES:
            connection.execute(query)

"""Load the raw CSV and ManagerHistory data sources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from thespecialbot.config import Settings, get_settings


class RawDataMissingError(FileNotFoundError):
    """Raised when one or more downloaded source files are unavailable."""


@dataclass
class RawData:
    appearances_df: pd.DataFrame
    club_games_df: pd.DataFrame
    clubs_df: pd.DataFrame
    competitions_df: pd.DataFrame
    game_events_df: pd.DataFrame
    game_lineups_df: pd.DataFrame
    games_df: pd.DataFrame
    players_df: pd.DataFrame
    transfers_df: pd.DataFrame
    national_teams_df: pd.DataFrame
    trophies_df: pd.DataFrame
    coaches_df: pd.DataFrame
    seasons_json: dict[str, Any]
    seasons_df: pd.DataFrame


def load_seasons_df(seasons_json: dict[str, Any]) -> pd.DataFrame:
    seasons_df = pd.json_normalize(seasons_json["seizoenen"])
    seasons_df = seasons_df.explode("trainers_seizoen", ignore_index=True)
    seasons_df["coach_name"] = seasons_df["trainers_seizoen"].apply(
        lambda value: value.get("naam") if isinstance(value, dict) else None
    )
    seasons_df["interim"] = seasons_df["trainers_seizoen"].apply(
        lambda value: value.get("interim") if isinstance(value, dict) else None
    )
    seasons_df = seasons_df.drop(columns=["trainers_seizoen"])
    return seasons_df


def _require_files(folder: Path, filenames: tuple[str, ...], source_name: str) -> None:
    missing = [filename for filename in filenames if not (folder / filename).is_file()]
    if missing:
        raise RawDataMissingError(
            f"Missing {source_name} file(s) in {folder}: {', '.join(missing)}. "
            "Run `python scripts/download_data.py` from the repository root first."
        )


def load_raw_data(settings: Settings | None = None) -> RawData:
    settings = settings or get_settings()
    player_scores_dir = settings.datasets_dir / "player-scores"
    more_data_dir = settings.datasets_dir / "more-football-data"
    managerhistory_dir = settings.datasets_dir / "managerhistory"

    player_scores_files = (
        "appearances.csv", "club_games.csv", "clubs.csv", "competitions.csv",
        "game_events.csv", "game_lineups.csv", "games.csv", "players.csv",
        "transfers.csv",
    )
    more_data_files = (
        "game_events.csv", "game_lineups.csv", "games.csv", "national_teams.csv",
        "players.csv", "transfers.csv", "trophies.csv",
    )
    _require_files(player_scores_dir, player_scores_files, "player-scores")
    _require_files(more_data_dir, more_data_files, "more-football-data")
    _require_files(managerhistory_dir, ("snapshot.json",), "ManagerHistory")

    appearances_df = pd.read_csv(player_scores_dir / "appearances.csv")
    club_games_df = pd.read_csv(player_scores_dir / "club_games.csv")
    clubs_df = pd.read_csv(player_scores_dir / "clubs.csv")
    competitions_df = pd.read_csv(player_scores_dir / "competitions.csv")
    game_events_df = pd.read_csv(player_scores_dir / "game_events.csv")
    game_lineups_df = pd.read_csv(player_scores_dir / "game_lineups.csv")
    games_df = pd.read_csv(player_scores_dir / "games.csv")
    players_df = pd.read_csv(player_scores_dir / "players.csv")
    transfers_df = pd.read_csv(player_scores_dir / "transfers.csv")

    game_events2_df = pd.read_csv(more_data_dir / "game_events.csv")
    game_lineups2_df = pd.read_csv(more_data_dir / "game_lineups.csv")
    games2_df = pd.read_csv(more_data_dir / "games.csv")
    national_teams_df = pd.read_csv(more_data_dir / "national_teams.csv")
    players2_df = pd.read_csv(more_data_dir / "players.csv")
    transfers2_df = pd.read_csv(more_data_dir / "transfers.csv")
    trophies_df = pd.read_csv(more_data_dir / "trophies.csv")

    game_events_df = pd.concat([game_events_df, game_events2_df])
    game_lineups_df = pd.concat([game_lineups_df, game_lineups2_df])
    games_df = pd.concat([games_df, games2_df])
    players_df = pd.concat([players_df, players2_df])
    transfers_df = pd.concat([transfers_df, transfers2_df])

    with (managerhistory_dir / "snapshot.json").open("r", encoding="utf-8") as file:
        seasons_json = json.load(file)
    coaches_df = pd.json_normalize(seasons_json["coaches"])
    seasons_df = load_seasons_df(seasons_json)

    return RawData(
        appearances_df=appearances_df,
        club_games_df=club_games_df,
        clubs_df=clubs_df,
        competitions_df=competitions_df,
        game_events_df=game_events_df,
        game_lineups_df=game_lineups_df,
        games_df=games_df,
        players_df=players_df,
        transfers_df=transfers_df,
        national_teams_df=national_teams_df,
        trophies_df=trophies_df,
        coaches_df=coaches_df,
        seasons_json=seasons_json,
        seasons_df=seasons_df,
    )

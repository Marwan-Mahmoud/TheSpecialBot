"""DataFrame transformations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from thespecialbot.data.loading import RawData


@dataclass
class ProcessedData:
    appearances_df: pd.DataFrame
    club_games_df: pd.DataFrame
    competitions_df: pd.DataFrame
    clubs_df: pd.DataFrame
    national_teams_df: pd.DataFrame
    transfers_df: pd.DataFrame
    players_df: pd.DataFrame
    coaches_df: pd.DataFrame
    seasons_df: pd.DataFrame
    trophies_df: pd.DataFrame
    games_df: pd.DataFrame
    game_lineups_df: pd.DataFrame
    game_events_df: pd.DataFrame

    def database_tables(self) -> dict[str, pd.DataFrame]:
        """Return DataFrame-to-SQL-table mapping and order."""
        return {
            "competitions": self.competitions_df,
            "clubs": self.clubs_df,
            "national_teams": self.national_teams_df,
            "transfers": self.transfers_df,
            "players": self.players_df,
            "coaches": self.coaches_df,
            "seasons": self.seasons_df,
            "games": self.games_df,
            "game_lineups": self.game_lineups_df,
            "game_events": self.game_events_df,
            "trophies": self.trophies_df,
        }


def preprocess_competitions_df(df: pd.DataFrame) -> pd.DataFrame:
    competition_columns = [
        "competition_id", "name", "sub_type", "type", "country_id", "country_name",
    ]
    return df[competition_columns].copy()


def preprocess_clubs_df(
    df: pd.DataFrame, competitions_df: pd.DataFrame
) -> pd.DataFrame:
    club_columns = [
        "club_id", "name", "domestic_competition_id", "stadium_name", "coach_name",
    ]
    clubs_df = df[club_columns].copy()
    clubs_df = clubs_df.merge(
        competitions_df[["competition_id", "country_name"]],
        left_on="domestic_competition_id",
        right_on="competition_id",
        how="left",
    ).drop(columns=["competition_id"])
    return clubs_df


def preprocess_national_teams_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["national_team_id", "name", "confederation", "fifa_ranking"]
    return df[columns].copy()


def preprocess_transfers_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "player_id", "transfer_season", "from_club_id", "to_club_id",
        "from_club_name", "to_club_name", "transfer_fee", "player_name",
    ]

    def get_season_start_year(season: str) -> int:
        year = int(season.split("/")[0])
        return 1900 + year if year >= 50 else 2000 + year

    def format_transfer_season(season: str) -> str:
        start_year = get_season_start_year(season)
        return f"{start_year}/{str(start_year+1)[-2:]}"

    df = df[columns].copy()
    df["season_year"] = df["transfer_season"].apply(get_season_start_year)
    df["transfer_season"] = df["transfer_season"].apply(format_transfer_season)
    df = df.sort_values(["player_id", "season_year"], ascending=[True, True])
    return df


def preprocess_players_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "player_id", "name", "current_club_id", "country_of_citizenship",
        "date_of_birth", "sub_position", "position", "foot", "current_club_name",
        "market_value_in_eur", "highest_market_value_in_eur",
    ]
    df = df[columns].copy()
    df["date_of_birth"] = pd.to_datetime(
        df["date_of_birth"], dayfirst=False, format="mixed"
    )
    df["date_of_birth"] = df["date_of_birth"].dt.strftime("%Y-%m-%d")
    return df


def preprocess_coaches_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["id", "naam", "nationaliteit"]].copy()
    df = df.rename(columns={"naam": "name", "nationaliteit": "nationality"})
    df["nationality"] = df["nationality"].replace("", pd.NA)
    return df


def preprocess_seasons_df(
    df: pd.DataFrame,
    seasons_json: dict,
    coaches_df: pd.DataFrame,
) -> pd.DataFrame:
    clubs_df = pd.json_normalize(seasons_json["clubs"])
    df = df.merge(
        clubs_df,
        left_on="club",
        right_on="id",
        how="left",
        suffixes=("", "_club1"),
    )
    df = df.merge(
        coaches_df,
        left_on="coachId",
        right_on="id",
        how="left",
        suffixes=("", "_coach2"),
    )
    columns = [
        "id", "naam", "seizoen", "land", "landstitel", "nationale_beker",
        "europese_prijs", "coach_name", "name", "nationality", "interim",
    ]
    df = df[columns].copy()
    df = df.rename(
        columns={
            "naam": "club",
            "seizoen": "season",
            "land": "country",
            "landstitel": "national_title",
            "nationale_beker": "national_cup",
            "europese_prijs": "europese_price",
            "name": "coach",
            "nationality": "coach_nationality",
        }
    )
    df["interim"] = df["interim"].fillna(False).astype(bool)
    df["coach"] = df["coach_name"].combine_first(df["coach"])
    df = df.drop(columns=["coach_name"])
    df["coach"] = df["coach"].replace("[Data Unavailable]", pd.NA)
    df = df.sort_values(["season", "club"], ascending=[True, True])
    df["id"] = range(1, len(df) + 1)
    return df


def preprocess_trophies_df(df: pd.DataFrame) -> pd.DataFrame:
    import re

    def normalize_season(season):
        season = str(season).strip()
        match = re.fullmatch(r'(\d{2})/(\d{2})', season)
        if match:
            start, end = match.groups()
            start_year = int(start)
            century = "20" if start_year <= 26 else "19"
            return f"{century}{start}/{end}"
        else:
            return season
    
    df = df.copy()
    df["season"] = df["season"].apply(normalize_season)
    return df


def preprocess_games_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game_id", "competition_id", "season", "round", "date", "aggregate",
        "home_club_id", "away_club_id", "home_club_name", "away_club_name",
        "home_club_goals", "away_club_goals", "home_club_formation",
        "away_club_formation", "home_club_manager_name", "away_club_manager_name",
        "stadium", "attendance", "referee",
    ]
    df = df[columns].copy()
    df = df.drop_duplicates("game_id")
    df["attendance"] = df["attendance"].astype("Int64")
    df["season"] = df["season"].apply(lambda value: f"{value}/{value + 1}")
    return df


def preprocess_game_lineups_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game_lineups_id", "game_id", "player_id", "club_id", "player_name",
        "type", "position", "number", "team_captain",
    ]
    df = df[columns].copy()
    df["number"] = pd.to_numeric(df["number"], errors="coerce").astype("Int16")
    df["team_captain"] = df["team_captain"].astype(bool)
    df = df.sort_values(
        by=["game_id", "club_id", "type", "number"],
        ascending=[True, True, True, True],
    )
    df = df.drop_duplicates(subset=['game_id', 'player_id'], keep='first')
    return df


def preprocess_game_events_df(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game_event_id", "game_id", "minute", "type", "club_id", "club_name",
        "player_id", "description", "player_in_id", "player_assist_id",
    ]
    df = df[columns].copy()
    df["description"] = (
        df["description"]
        .str.replace(r"Tournament Goal|Tournament Assist", "", regex=True)
        .str.replace(r"Goal of the Season|Assist of the Season", "", regex=True)
        .str.replace(r"\s*,", ",", regex=True)
        .str.replace(r"^,\s*", "", regex=True)
        .str.replace(r"\d+\.\s*", "", regex=True)
        .str.replace(r":,", ":", regex=True)
        .str.replace(r",\s*$", "", regex=True)
        .str.strip()
        .str.replace(r",?\s*Assist:$", "", regex=True)
        .replace("", pd.NA)
        .replace(np.nan, pd.NA)
    )
    df["description"] = df["description"].astype(str)
    df["player_in_id"] = df["player_in_id"].astype("Int64")
    df["player_assist_id"] = df["player_assist_id"].astype("Int64")
    df = df.drop_duplicates(subset=['game_id', 'minute', 'player_id', 'type', 'description'], keep='first')
    return df


def preprocess_data(raw: RawData) -> ProcessedData:
    """Run preprocessing sequence and return all DataFrames."""
    competitions_df = preprocess_competitions_df(raw.competitions_df)
    clubs_df = preprocess_clubs_df(raw.clubs_df, competitions_df)
    national_teams_df = preprocess_national_teams_df(raw.national_teams_df)
    transfers_df = preprocess_transfers_df(raw.transfers_df)
    players_df = preprocess_players_df(raw.players_df)
    coaches_df = preprocess_coaches_df(raw.coaches_df)
    seasons_df = preprocess_seasons_df(raw.seasons_df, raw.seasons_json, coaches_df)
    games_df = preprocess_games_df(raw.games_df)
    game_lineups_df = preprocess_game_lineups_df(raw.game_lineups_df)
    game_events_df = preprocess_game_events_df(raw.game_events_df)

    return ProcessedData(
        appearances_df=raw.appearances_df,
        club_games_df=raw.club_games_df,
        competitions_df=competitions_df,
        clubs_df=clubs_df,
        national_teams_df=national_teams_df,
        transfers_df=transfers_df,
        players_df=players_df,
        coaches_df=coaches_df,
        seasons_df=seasons_df,
        trophies_df=raw.trophies_df,
        games_df=games_df,
        game_lineups_df=game_lineups_df,
        game_events_df=game_events_df,
    )

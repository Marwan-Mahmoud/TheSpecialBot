"""Natural-language football documents generated from processed DataFrames."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from thespecialbot.data.preprocessing import ProcessedData


def _document(**kwargs):
    # Keep the core preprocessing package importable without importing the
    # full LangChain stack; Document is needed only during document generation.
    from langchain_core.documents import Document

    return Document(**kwargs)


def create_competitions_docs(df: pd.DataFrame) -> list:
    documents = []
    for row in df.itertuples(index=False):
        competition_id = row.competition_id
        name = row.name
        sub_type = row.sub_type
        competition_type = row.type
        country_name = row.country_name

        content = f"The {name} is a football competition"
        if pd.notna(country_name):
            content += f" in {country_name}"
        content += "."

        if (pd.notna(competition_type) and competition_type != "other") or pd.notna(sub_type):
            content += " It is classified as"
            if pd.notna(sub_type):
                content += f" {sub_type}"
            if pd.notna(competition_type) and competition_type != "other":
                content += f" {competition_type}"
            content += "."

        content += f" Its competition identifier is {competition_id}."
        documents.append(
            _document(
                id=f"competition:{competition_id}",
                page_content=content,
                metadata={
                    "entity_type": "competition",
                    "competition_id": competition_id,
                    "name": name,
                    "type": competition_type,
                    "country_name": country_name if pd.notna(country_name) else None,
                },
            )
        )
    return documents


def create_clubs_docs(df: pd.DataFrame) -> list:
    documents = []
    for row in df.itertuples(index=False):
        club_id = row.club_id
        name = row.name
        competition_id = row.domestic_competition_id
        stadium_name = row.stadium_name
        coach_name = row.coach_name
        country_name = row.country_name

        content = f"{name} is a football club"
        if pd.notna(country_name):
            content += f" in {country_name}"
        content += "."
        if pd.notna(stadium_name):
            content += f" Its home stadium is {stadium_name}."
        if pd.notna(coach_name):
            content += f" Its coach is {coach_name}."
        content += f" Its club identifier is {club_id}."
        if pd.notna(competition_id):
            content += f" Its competition identifier is {competition_id}."

        documents.append(
            _document(
                id=f"club:{club_id}",
                page_content=content,
                metadata={
                    "entity_type": "club",
                    "club_id": str(club_id),
                    "name": name,
                    "domestic_competition_id": competition_id,
                    "stadium_name": stadium_name,
                    "coach_name": coach_name,
                    "country_name": country_name,
                },
            )
        )
    return documents


def create_national_teams_docs(df: pd.DataFrame) -> list:
    documents = []
    for row in df.itertuples(index=False):
        team_id = row.national_team_id
        name = row.name
        confederation = row.confederation
        fifa_ranking = row.fifa_ranking

        content = f"{name} is a national football team."
        if pd.notna(confederation):
            content += f" It belongs to the {confederation} confederation."
        if pd.notna(fifa_ranking):
            content += f" Its FIFA world ranking is {fifa_ranking}."
        content += f" Its team identifier is {team_id}."

        documents.append(
            _document(
                id=f"national_team:{team_id}",
                page_content=content,
                metadata={
                    "entity_type": "national_team",
                    "national_team_id": str(team_id),
                    "name": name,
                    "confederation": confederation,
                    "fifa_ranking": int(fifa_ranking),
                },
            )
        )
    return documents


def create_players_docs(df: pd.DataFrame, transfer_history_map: dict) -> list:
    documents = []
    for row in df.itertuples(index=False):
        player_id = row.player_id
        name = row.name
        current_club_id = row.current_club_id
        country_of_citizenship = row.country_of_citizenship
        date_of_birth = row.date_of_birth
        sub_position = row.sub_position
        position = row.position
        foot = row.foot
        current_club_name = row.current_club_name
        market_value_in_eur = row.market_value_in_eur
        highest_market_value_in_eur = row.highest_market_value_in_eur

        content = f"{name} is a football player."
        if pd.notna(country_of_citizenship):
            content += f" His country of citizenship is {country_of_citizenship}."
        if pd.notna(date_of_birth):
            date_of_birth = datetime.strptime(date_of_birth, "%Y-%m-%d")
            date_of_birth = date_of_birth.strftime("%B %d, %Y")
            date_of_birth = date_of_birth.replace(" 0", " ")
            content += f" He was born on {date_of_birth}."
        if pd.notna(position):
            content += f" He plays as a {position}."
        if pd.notna(sub_position):
            content += f" His specific position is {sub_position}."
        if pd.notna(foot):
            content += f" His preferred foot is {foot}."

        if pd.notna(current_club_name) or current_club_name != "-tm":
            if current_club_name == "retired":
                content += " He is currently retired."
            else:
                content += f" He currently plays for {current_club_name}."

        if pd.notna(market_value_in_eur):
            content += f" His market value is €{market_value_in_eur:,.0f}."
        content += f" His identifier is {player_id}."
        if pd.notna(current_club_id):
            content += f" His current club's identifier is {current_club_id}."
        if pd.notna(highest_market_value_in_eur):
            content += f" His highest recorded market value is €{highest_market_value_in_eur:,.0f}."

        transfers = transfer_history_map.get(player_id, [])
        if transfers:
            content += "\n\nTransfer history:\n"
            for transfer in transfers:
                from_club_name = transfer["from_club_name"]
                to_club_name = transfer["to_club_name"]
                if pd.isna(from_club_name) and pd.isna(to_club_name):
                    continue

                fee = transfer["transfer_fee"]
                fee_text = (
                    f"for €{fee:,.0f}" if pd.notna(fee) else "for an undisclosed fee"
                )
                content += f"In the {transfer['transfer_season']} season, "
                if to_club_name == "retired":
                    content += "he retired from professional football.\n"
                else:
                    content += "he moved"
                    if pd.notna(from_club_name):
                        content += f" from {from_club_name}"
                    if pd.notna(to_club_name):
                        content += f" to {to_club_name}"
                    content += f" {fee_text}.\n"

        documents.append(
            _document(
                id=f"player:{player_id}",
                page_content=content,
                metadata={
                    "entity_type": "player",
                    "player_id": str(player_id),
                    "name": name,
                    "current_club_id": str(current_club_id),
                    "current_club_name": current_club_name,
                    "country_of_citizenship": country_of_citizenship,
                    "position": position,
                    "sub_position": sub_position,
                },
            )
        )
    return documents


def create_coaches_docs(df: pd.DataFrame) -> list:
    documents = []
    for row in df.itertuples(index=False):
        coach_id = row.id
        name = row.name
        nationality = row.nationality
        content = f"{name} is a football manager."
        if pd.notna(nationality):
            content += f" His nationality is {nationality}."
        content += f" His identifier is {coach_id}."
        documents.append(
            _document(
                id=f"coach:{coach_id}",
                page_content=content,
                metadata={
                    "entity_type": "coach",
                    "coach_id": str(coach_id),
                    "name": name,
                    "nationality": nationality,
                },
            )
        )
    return documents


def create_seasons_docs(df: pd.DataFrame) -> list:
    documents = []
    for (club, season), group in df.groupby(["club", "season"], dropna=False):
        first = group.iloc[0]
        content = f"{club} participated in the {season} season."
        if pd.notna(first["country"]):
            content += f" The club is based in {first['country']}."

        achievements = []
        if pd.notna(first["national_title"]):
            achievements.append("won the national league title")
        if pd.notna(first["national_cup"]):
            achievements.append("won the national cup")
        if pd.notna(first["europese_price"]):
            achievements.append("won a European trophy")
        if achievements:
            content += f" During this season, the club {' and '.join(achievements)}."

        managers = group[["coach", "coach_nationality", "interim"]].drop_duplicates()
        managers = managers[managers["coach"].notna()]
        if not managers.empty:
            content += "\n\nManagers:\n"
            for manager in managers.itertuples(index=False):
                role = "interim manager" if manager.interim else "manager"
                content += f"{manager.coach} served as {role}."
                if pd.notna(manager.coach_nationality):
                    content += f" His nationality is {manager.coach_nationality}."
                content += "\n"

        documents.append(
            _document(
                id=f"season:{first['id']}",
                page_content=content,
                metadata={
                    "entity_type": "season",
                    "club": club,
                    "season": season,
                    "country": first["country"],
                },
            )
        )
    return documents


def create_trophies_docs(df: pd.DataFrame) -> list:
    documents = []
    for row in df.itertuples(index=False):
        trophy_id = row.trophy_id
        competition_id = row.competition_id
        competition_name = row.competition_name
        competition_type = row.competition_type
        season = row.season
        club_id = row.club_id
        club_name = row.club_name
        manager = row.manager

        content = (
            f"{club_name} won the {competition_name} "
            f"trophy in the {season} season."
        )
        if pd.notna(competition_type):
            content += f" The competition type is {competition_type}."
        if pd.notna(manager):
            content += f" The team's manager was {manager}."
        content += (
            f" The competition identifier is {competition_id}."
            f" The club identifier is {club_id}."
        )
        documents.append(
            _document(
                id=f"trophy:{trophy_id}",
                page_content=content,
                metadata={
                    "entity_type": "trophy",
                    "trophy_id": trophy_id,
                    "competition_id": competition_id,
                    "competition_name": competition_name,
                    "competition_type": competition_type,
                    "season": str(season),
                    "club_id": club_id,
                    "club_name": club_name,
                    "manager": manager,
                },
            )
        )
    return documents


def has_value(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def to_text(value: Any) -> str | None:
    return str(value).strip() if has_value(value) else None


def get_group(grouped_df, game_id):
    try:
        return grouped_df.get_group(game_id)
    except KeyError:
        return None


def create_games_docs(
    games_df: pd.DataFrame,
    competitions_df: pd.DataFrame,
    clubs_df: pd.DataFrame,
    players_df: pd.DataFrame,
    game_lineups_df: pd.DataFrame,
    game_events_df: pd.DataFrame,
) -> list:
    documents = []

    competition_names = (
        competitions_df.drop_duplicates("competition_id")
        .set_index("competition_id")["name"].to_dict()
    )
    clubs_lookup = (
        clubs_df.drop_duplicates("club_id")
        .set_index("club_id")[["name", "country_name"]].to_dict("index")
    )
    players_lookup = (
        players_df.dropna(subset=["player_id", "name"])
        .drop_duplicates("player_id").set_index("player_id")["name"].to_dict()
    )
    game_lineups_players_lookup = (
        game_lineups_df.dropna(subset=["game_id", "player_id"])
        .set_index(["game_id", "player_id"])["player_name"].to_dict()
    )
    lineups_by_game = game_lineups_df.groupby("game_id", sort=False)
    sorted_events_df = game_events_df.sort_values(
        ["game_id", "minute"], kind="stable"
    )
    events_by_game = sorted_events_df.groupby("game_id", sort=False)

    for game in games_df.itertuples(index=False):
        game_id = game.game_id
        competition_name = to_text(competition_names.get(game.competition_id))
        home_info = clubs_lookup.get(game.home_club_id, {})
        away_info = clubs_lookup.get(game.away_club_id, {})
        home_name = (
            to_text(home_info.get("name"))
            or to_text(game.home_club_name)
            or f"Club {game.home_club_id}"
        )
        away_name = (
            to_text(away_info.get("name"))
            or to_text(game.away_club_name)
            or f"Club {game.away_club_id}"
        )
        home_country = to_text(home_info.get("country_name"))
        away_country = to_text(away_info.get("country_name"))

        home_goals = int(game.home_club_goals)
        away_goals = int(game.away_club_goals)
        content_parts = [
            f"Match: {home_name} vs {away_name}.",
            f"Game ID: {game_id}.",
            f"Final score: {home_name} {home_goals}-{away_goals} {away_name}.",
        ]
        if competition_name:
            content_parts.append(f"Competition: {competition_name}.")
        if has_value(game.competition_id):
            content_parts.append(f"Competition ID: {game.competition_id}.")
        if has_value(game.season):
            content_parts.append(f"Season: {game.season}.")
        if has_value(game.round):
            content_parts.append(f"Round: {to_text(game.round)}.")
        if has_value(game.date):
            content_parts.append(f"Date: {to_text(game.date)}.")
        if has_value(game.aggregate):
            content_parts.append(f"Aggregate score: {to_text(game.aggregate)}.")

        home_details = [f"Home team: {home_name}"]
        away_details = [f"Away team: {away_name}"]
        home_details.append(f"Home team's ID: {game.home_club_id}")
        away_details.append(f"Away team's ID: {game.away_club_id}")
        if home_country:
            home_details.append(f"Country: {home_country}")
        if away_country:
            away_details.append(f"Country: {away_country}")
        if has_value(game.home_club_manager_name):
            home_details.append(f"Manager: {to_text(game.home_club_manager_name)}")
        if has_value(game.away_club_manager_name):
            away_details.append(f"Manager: {to_text(game.away_club_manager_name)}")
        if has_value(game.home_club_formation):
            home_details.append(f"Formation: {to_text(game.home_club_formation)}")
        if has_value(game.away_club_formation):
            away_details.append(f"Formation: {to_text(game.away_club_formation)}")
        content_parts.append("; ".join(home_details) + ".")
        content_parts.append("; ".join(away_details) + ".")

        if has_value(game.stadium):
            content_parts.append(f"Stadium: {to_text(game.stadium)}.")
        if has_value(game.attendance):
            content_parts.append(f"Attendance: {int(game.attendance):,}.")
        if has_value(game.referee):
            content_parts.append(f"Referee: {to_text(game.referee)}.")

        lineup_group = get_group(lineups_by_game, game_id)
        game_player_names = {}
        team_lineups = {
            "home": {"starting_lineup": [], "substitutes": []},
            "away": {"starting_lineup": [], "substitutes": []},
        }
        if lineup_group is not None:
            for lineup in lineup_group.itertuples(index=False):
                player_id = lineup.player_id
                player_name = (
                    to_text(lineup.player_name)
                    or to_text(players_lookup.get(player_id))
                )
                if player_name:
                    game_player_names[player_id] = player_name
                else:
                    player_name = f"Player ID {player_id}"

                if lineup.club_id == game.home_club_id:
                    team_key = "home"
                elif lineup.club_id == game.away_club_id:
                    team_key = "away"
                else:
                    team_key = None

                position = to_text(lineup.position)
                number = to_text(lineup.number)
                captain = lineup.team_captain
                entry = player_name
                details = []
                if position:
                    details.append(position)
                if number:
                    details.append(f"Number {number}")
                if captain:
                    details.append("Captain")
                if details:
                    entry += f" ({', '.join(details)})"
                lineup_type = to_text(lineup.type)
                if team_key:
                    team_lineups[team_key][lineup_type].append(entry)

        lineup_content = []
        for team_key, team_name in [("home", home_name), ("away", away_name)]:
            team_lineup = team_lineups[team_key]
            for lineup_type, section_name in [
                ("starting_lineup", "Starting lineup"),
                ("substitutes", "Substitutes"),
            ]:
                entries = team_lineup[lineup_type]
                if entries:
                    lineup_content.append(f"{team_name} - {section_name}:")
                    for entry in entries:
                        lineup_content.append(f"- {entry}")
        if lineup_content:
            content_parts.append("Lineups:")
            content_parts.extend(lineup_content)

        event_group = get_group(events_by_game, game_id)
        if event_group is not None and not event_group.empty:
            content_parts.append("Game events:")
            for event in event_group.itertuples(index=False):
                event_type = to_text(event.type) or "Event"
                event_player = (
                    to_text(game_player_names.get(event.player_id))
                    or to_text(game_lineups_players_lookup.get((game_id, event.player_id)))
                    or to_text(players_lookup.get(event.player_id))
                )
                if event.club_id == game.home_club_id:
                    event_team = home_name
                elif event.club_id == game.away_club_id:
                    event_team = away_name
                else:
                    event_team = to_text(event.club_name) or f"Club {event.club_id}"
                event_text = f"- {event.minute}' - {event_type} ({event_team})"
                if has_value(event.player_in_id):
                    if event_player:
                        event_text += f" - Player out: {event_player}"
                    else:
                        event_text += f" - Player in ID: {event.player_id}"
                    incoming_player = (
                        to_text(game_player_names.get(event.player_in_id))
                        or to_text(game_lineups_players_lookup.get((game_id, event.player_in_id)))
                        or to_text(players_lookup.get(event.player_in_id))
                    )
                    if incoming_player:
                        event_text += f" - Player in: {incoming_player}"
                    else:
                        event_text += f" - Player in ID: {event.player_in_id}"
                else:
                    if event_player:
                        event_text += f" - Player: {event_player}"
                    else:
                        event_text += f" - Player ID: {event.player_id}"

                if has_value(event.player_assist_id):
                    assist_player = (
                        to_text(game_player_names.get(event.player_assist_id))
                        or to_text(game_lineups_players_lookup.get((game_id, event.player_assist_id)))
                        or to_text(players_lookup.get(event.player_assist_id))
                    )
                    if assist_player:
                        event_text += f" - Assist: {assist_player}"
                    else:
                        event_text += f" - Assist player ID: {event.player_assist_id}"

                description = to_text(event.description)
                if description:
                    event_text += f" - {description}"
                content_parts.append(event_text)

        metadata = {
            "entity_type": "game",
            "game_id": int(game_id),
            "home_club_id": int(game.home_club_id),
            "away_club_id": int(game.away_club_id),
            "home_club_goals": home_goals,
            "away_club_goals": away_goals,
        }
        if has_value(game.competition_id):
            metadata["competition_id"] = str(game.competition_id)
        if competition_name:
            metadata["competition_name"] = competition_name
        if has_value(game.season):
            metadata["season"] = game.season
        if has_value(game.round):
            metadata["round"] = to_text(game.round)
        if has_value(game.date):
            metadata["date"] = to_text(game.date)
        metadata["home_club_name"] = home_name
        metadata["away_club_name"] = away_name
        if home_country:
            metadata["home_country"] = home_country
        if away_country:
            metadata["away_country"] = away_country

        documents.append(
            _document(
                id=f"game:{game_id}",
                page_content="\n".join(content_parts),
                metadata=metadata,
            )
        )
    return documents


def clean_metadata(metadata: dict) -> dict:
    cleaned = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if pd.isna(value):
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def clean_documents(documents: list) -> list:
    return [
        _document(
            id=doc.id,
            page_content=doc.page_content,
            metadata=clean_metadata(doc.metadata),
        )
        for doc in documents
    ]


def generate_all_documents(processed: ProcessedData) -> dict[str, list]:
    transfer_history_map = {
        player_id: group[
            ["transfer_season", "from_club_name", "to_club_name", "transfer_fee"]
        ].to_dict("records")
        for player_id, group in processed.transfers_df.groupby("player_id")
    }

    documents = {
        "competitions": create_competitions_docs(processed.competitions_df),
        "clubs": create_clubs_docs(processed.clubs_df),
        "national_teams": create_national_teams_docs(processed.national_teams_df),
        "players": create_players_docs(processed.players_df, transfer_history_map),
        "coaches": create_coaches_docs(processed.coaches_df),
        "seasons": create_seasons_docs(processed.seasons_df),
        "trophies": create_trophies_docs(processed.trophies_df),
        "games": create_games_docs(
            processed.games_df,
            processed.competitions_df,
            processed.clubs_df,
            processed.players_df,
            processed.game_lineups_df,
            processed.game_events_df,
        ),
    }

    for key in (
        "competitions", "clubs", "national_teams", "players",
        "coaches", "seasons", "trophies", "games",
    ):
        documents[key] = clean_documents(documents[key])
    return documents

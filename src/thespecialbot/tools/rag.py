"""Football knowledge-base retrieval tool."""

from __future__ import annotations


RAG_TOOL_NAME = "football_knowledge_search"
RAG_TOOL_DESCRIPTION = """
Search the football knowledge base for information about football entities, historical records, and matches.

The knowledge base contains the following document types:
Competitions: Football competitions, including their names, countries, types, tiers, and identifiers.
Clubs: Football clubs, including their country, home stadium, coach, domestic competition, and identifiers.
National Teams: National football teams, including their confederation, FIFA ranking, and identifiers.
Players: Football players, including their nationality, date of birth, positions, preferred foot, current club, market values, identifiers, and transfer history.
Coaches: Football managers, including their nationality and identifiers.
Seasons: Historical club seasons, including the club, country, season, domestic league and cup achievements, European trophies, and managers.
Trophies: Trophy records, including the winning club or national team, competition, season, competition type, manager, and identifiers.
Games: Historical football matches, including match details, scores, competitions, seasons, rounds, dates, teams, managers, stadiums, attendance, referees, starting lineups, substitutes, and match events such as goals, assists, cards, and substitutions.

Use this tool to retrieve relevant football information from the knowledge base for football-related questions.
Retrieved documents may contain entity identifiers that can be used with the SQL database tool to perform more detailed queries or retrieve related records.
"""


def create_rag_tool(retriever):
    from langchain_classic.tools.retriever import create_retriever_tool

    return create_retriever_tool(
        retriever,
        name=RAG_TOOL_NAME,
        description=RAG_TOOL_DESCRIPTION,
    )

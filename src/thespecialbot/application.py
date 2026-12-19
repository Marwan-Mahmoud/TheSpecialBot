"""One-time construction of all application runtime components."""

from __future__ import annotations

from dataclasses import dataclass

from thespecialbot.agent import build_agent
from thespecialbot.artifacts import validate_prepared_artifacts
from thespecialbot.config import Settings, get_settings, validate_runtime_credentials
from thespecialbot.llm import create_llm
from thespecialbot.memory import create_checkpointer
from thespecialbot.observability import configure_observability
from thespecialbot.retrieval.pipeline import RetrievalComponents, load_retrieval_pipeline
from thespecialbot.tools.rag import create_rag_tool
from thespecialbot.tools.sql import create_sql_tools
from thespecialbot.tools.web_search import create_web_search_tool


@dataclass
class ApplicationRuntime:
    settings: Settings
    llm: object
    agent: object
    checkpointer: object
    retrieval: RetrievalComponents
    sql_engine: object

    def answer(self, question: str, thread_id: str) -> str:
        """Run one turn on the supplied session's existing conversation thread."""
        from langchain_core.messages import AIMessage, HumanMessage

        result = self.agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={
                "recursion_limit": self.settings.recursion_limit,
                "configurable": {"thread_id": thread_id},
            },
        )
        for message in reversed(result.get("messages", [])):
            if isinstance(message, AIMessage) and not message.tool_calls:
                content = message.content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    text_parts = [
                        item.get("text", "")
                        for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    ]
                    return "\n".join(part for part in text_parts if part)
                return str(content)
        return "I couldn't produce a final response for that turn. Please try again."


def build_runtime(settings: Settings | None = None) -> ApplicationRuntime:
    """Load prepared artifacts and construct the LLM, tools, and agent once.

    This function does not download raw Kaggle/ManagerHistory data, preprocess
    DataFrames, regenerate documents, create SQLite tables, or build Chroma.
    """
    settings = settings or get_settings()
    configure_observability(settings)
    validate_prepared_artifacts(settings)
    validate_runtime_credentials(settings)

    llm = create_llm(settings)
    retrieval = load_retrieval_pipeline(settings)
    rag_tool = create_rag_tool(retrieval.retriever)
    sql_tools, sql_engine = create_sql_tools(
        llm=llm,
        db_path=settings.database_path,
        settings=settings,
    )
    tavily_tool = create_web_search_tool(settings)
    tools = [rag_tool, *sql_tools, tavily_tool]
    checkpointer = create_checkpointer()
    agent = build_agent(
        llm=llm,
        tools=tools,
        settings=settings,
        checkpointer=checkpointer,
    )

    return ApplicationRuntime(
        settings=settings,
        llm=llm,
        agent=agent,
        checkpointer=checkpointer,
        retrieval=retrieval,
        sql_engine=sql_engine,
    )

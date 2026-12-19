"""Short-term in-memory LangGraph checkpointing and history middleware."""

from __future__ import annotations
from thespecialbot.config import Settings, get_settings


def create_checkpointer():
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


def create_memory_middleware(llm, settings: Settings | None = None) -> list:
    """Create summarization and tool-message cleanup middleware."""
    from langchain.agents.middleware import SummarizationMiddleware

    settings = settings or get_settings()

    return [
        SummarizationMiddleware(
            model=llm,
            trigger=("messages", settings.summarization_trigger_messages),
            keep=("messages", settings.summarization_keep_messages),
        ),
        create_remove_tool_messages_middleware(),
    ]


def create_remove_tool_messages_middleware():
    """Keep human messages and final AI responses in checkpointed history."""
    from langchain.agents.middleware import after_agent
    from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

    @after_agent
    def remove_tool_messages(state, runtime):
        removals = []
        for message in state["messages"]:
            # Preserve user messages and final assistant responses.
            if isinstance(message, HumanMessage):
                continue
            if isinstance(message, AIMessage) and not message.tool_calls:
                continue
            removals.append(RemoveMessage(id=message.id))
        return {"messages": removals} if removals else None

    return remove_tool_messages

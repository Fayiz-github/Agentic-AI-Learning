# state.py
# ─────────────────────────────────────────────────────────────────────────────
# Defines AgentState — the shared data container passed from one LangGraph
# node to the next, like a relay baton in a race.
# Every other file in Week 2 imports AgentState from here.
# ─────────────────────────────────────────────────────────────────────────────

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    # Full conversation history — every HumanMessage, AIMessage, ToolMessage,
    # and SystemMessage goes into this list.
    # add_messages tells LangGraph: when a node returns new messages, append them
    # to this list automatically. Each node only needs to return the NEW message.
    messages: Annotated[list[AnyMessage], add_messages]

    # Unique name or ID for the person currently chatting (e.g. "alice" or "traveller_01").
    # Used to load and save that person's long-term preferences between sessions.
    user_id: str

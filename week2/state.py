# state.py — Shared state that flows through every node in the LangGraph agent.
# All Week 2 graphs import AgentState from here.

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    # The full conversation history.
    # add_messages means nodes just return new messages and LangGraph appends them automatically.
    messages: Annotated[list[AnyMessage], add_messages]

    # Which user is chatting — used to load and save their long-term memory.
    user_id: str

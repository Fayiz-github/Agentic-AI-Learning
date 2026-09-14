"""
agent_langgraph.py — Week 1's ReAct agent rebuilt in LangGraph.

Week 1 used a raw OpenAI client with a hand-written for-loop.
Week 2 uses a LangGraph StateGraph with ToolNode and ChatOpenAI.

Same three tools (calculator, get_weather, read_file), same test queries.
A comparison table is printed at the end.

Run:
    python agent_langgraph.py
"""

import os
import sqlite3
from dotenv import load_dotenv

# load_dotenv() reads the .env file and adds OPENAI_API_KEY to os.environ
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode   # handles tool dispatch automatically
from langgraph.checkpoint.sqlite import SqliteSaver

from state import AgentState   # our shared state: messages + user_id
from tools import calculator, get_weather, read_file

# Create the db/ directory if it doesn't exist yet
os.makedirs("db", exist_ok=True)

# Use the same three tools as Week 1 so the comparison is fair
WEEK1_TOOLS = [calculator, get_weather, read_file]

# Create the LLM — temperature=0.2 keeps answers focused but not too rigid
llm = ChatOpenAI(
    model="gpt-5-nano",
    temperature=0.2,
    api_key=os.environ.get("OPENAI_API_KEY"),
)

# bind_tools() tells the model which tools exist and how to call them
llm_with_tools = llm.bind_tools(WEEK1_TOOLS)

# SystemMessage gives the model its instructions before the conversation starts
SYSTEM = SystemMessage(
    content="""\
You are a precise assistant. Follow the ReAct pattern:
1. REASON  — think step-by-step about what you need.
2. ACT     — call a tool when you need external information.
3. OBSERVE — read the tool result carefully.
4. REPEAT  — reason again if more steps are needed.
5. ANSWER  — reply directly once you have all the information.

Rules:
- Never guess facts a tool can verify.
- If a tool returns ERROR, report it. Do not retry the same call.
- Keep final answers concise and factual.
"""
)


# ---------------------------------------------------------------------------
# Graph nodes — each is a function that does one job
# ---------------------------------------------------------------------------

def agent_node(state: AgentState) -> dict:
    """Send all current messages to the LLM. It will either answer or request a tool call."""
    # invoke() sends the full message list to the model and returns its response
    response = llm_with_tools.invoke(state["messages"])
    # Returning {"messages": [response]} appends the response to the conversation
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """Decide what to do after the agent responds.
    If it wants to use a tool, go run the tool. If it gave a final answer, stop."""
    # The most recent message is the model's latest response
    last_message = state["messages"][-1]

    # Check if the model is requesting any tool calls
    # hasattr() checks if the attribute exists before we try to read it
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"   # go run the tools

    return END   # no tool calls = final answer, stop the graph


# ---------------------------------------------------------------------------
# Build the graph
#
# Flow: START -> agent -> [conditional] -> tools -> agent -> ... -> END
#
# LangGraph's ToolNode handles everything tool-related automatically:
#   - Reads the tool name and arguments from the model's response
#   - Calls the right tool function
#   - Returns the result as a ToolMessage
#   - Runs multiple tool calls in parallel if the model asks for them
# ---------------------------------------------------------------------------

# Open a SQLite database for saving conversation state between runs
db_connection = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
checkpointer  = SqliteSaver(db_connection)

graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(WEEK1_TOOLS))   # replaces Week 1's manual dispatch loop
graph_builder.set_entry_point("agent")

# After "agent" runs, call should_continue() to decide where to go next
graph_builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", END: END},
)

# After tools run, always go back to the agent so it can read the tool result
graph_builder.add_edge("tools", "agent")

# compile() finalises the graph and attaches the checkpointer for state saving
graph = graph_builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Test queries — same as Week 1 for a direct comparison
# ---------------------------------------------------------------------------

TEST_QUERIES = [
    "What is sqrt(144) + 2**8?",
    "What is the current temperature in Tokyo?",
    "Read data/city_guides/paris.txt and count how many lines it has.",
    "Compare the weather in Paris and Mumbai right now.",
]


def get_final_answer(result: dict) -> str:
    """Walk backwards through the messages to find the agent's final text answer.
    We skip messages that have pending tool calls — those aren't final answers yet."""

    # reversed() walks the list from the end (newest) to the start (oldest)
    messages_newest_first = list(reversed(result["messages"]))

    for msg in messages_newest_first:
        # Skip if it's not an AI message (could be a user message or tool result)
        if not isinstance(msg, AIMessage):
            continue

        # Skip if there is no text content
        if not msg.content:
            continue

        # Skip if the model is requesting a tool call (not a final answer yet)
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            continue

        # This message has content and no tool calls — it's the final answer
        return msg.content

    return "(no final answer found)"


if __name__ == "__main__":
    for i, query in enumerate(TEST_QUERIES):
        print("\n" + "=" * 60)
        print("USER: " + query)
        print("=" * 60)

        # Each query gets its own thread_id so their histories don't mix
        config = {"configurable": {"thread_id": "day2-test-" + str(i)}}

        result = graph.invoke(
            {
                "messages": [SYSTEM, HumanMessage(content=query)],
                "user_id": "test_user",
            },
            config,
        )

        # Print any tool calls the agent made
        for msg in result["messages"]:
            if isinstance(msg, AIMessage):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        print("  Tool called: " + tool_call["name"] + "(" + str(tool_call["args"]) + ")")

        print("\nAGENT: " + get_final_answer(result))

    # Print a side-by-side comparison of Week 1 vs Week 2
    print("\n" + "=" * 60)
    print("ARCHITECTURAL COMPARISON: Week 1 vs. Week 2")
    print("=" * 60)
    print("""
+-----------------------------+---------------------------+--------------------------+
| Concern                     | Week 1 (raw loop)         | Week 2 (LangGraph)       |
+-----------------------------+---------------------------+--------------------------+
| Agent loop code             | ~60 lines (for-loop)      | ~15 lines (graph defn)   |
| Tool dispatch               | Manual DISPATCH dict      | Automatic via ToolNode   |
| JSON arg parsing            | Manual json.loads + try   | Handled by ToolNode      |
| Error handling              | Manual try/except + log   | Handled by ToolNode      |
| Multi-turn conversation     | Not supported             | Built-in (thread_id)     |
| State persistence           | None — resets every run   | SQLite checkpoints       |
| Parallel tool calls         | Manual for tc in calls:   | Automatic (ToolNode)     |
| Adding a new tool           | Schema + DISPATCH entry   | Append to tools list     |
| Debugging unexpected stops  | Easy — it's your code     | Harder — framework logic |
| Streaming token-by-token    | Not with raw client loop  | graph.stream() built-in  |
| Human-in-the-loop pausing   | Would need to build       | interrupt_before= param  |
+-----------------------------+---------------------------+--------------------------+

Key insight: LangGraph gives you conversation persistence, automatic tool dispatch,
parallel tool calls, streaming, and human-in-the-loop support for free. The trade-off
is that the iteration logic is inside the framework, making some failures harder to debug.
""")
    print("[Day 2 complete]")

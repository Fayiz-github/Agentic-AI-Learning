"""
agent.py — Week 2 final deliverable: full travel-guide agent.

Graph flow:
  START -> load_memory -> agent -> [tool calls?] -> tools -> agent (loop)
                                                 |
                                            save_memory -> END

Features:
  - LangGraph graph with conditional routing and a tool-call loop
  - SQLite checkpointing — conversation survives process restarts
  - RAG: hybrid semantic + keyword search over 5 city guides
  - 4 tools: calculator, get_weather, read_file, search_documents
  - Long-term memory: user preferences persist across sessions (JSON file)
  - Short-term memory: summarisation kicks in when conversation grows past 12 messages
  - Episodic memory: LLM extracts and saves a session record after every turn

Setup (run once):
    pip install -r requirements.txt
    python day3_rag_pipeline.py   # builds the ChromaDB index

Run:
    python agent.py                    # default user + session
    python agent.py alice              # named user (preferences saved under "alice")
    python agent.py alice session_2    # named user, specific conversation thread
"""

import os
import sqlite3
import sys    # sys.argv lets us read command-line arguments
import uuid   # uuid.uuid4() generates a unique random ID
from dotenv import load_dotenv

load_dotenv()   # reads GROQ_API_KEY from .env into os.environ

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from state import AgentState         # shared state: messages + user_id
from prompts import SYSTEM_PROMPT    # the agent's instructions
from tools import ALL_TOOLS          # all 4 tools the agent can call
from memory import load_preferences, extract_and_save, summarize_if_long

# Make sure the db/ folder exists (holds SQLite and ChromaDB files)
os.makedirs("db", exist_ok=True)

# Create the LLM.
# temperature=0.2 makes answers focused but not completely rigid.
# max_tokens=2048 limits how long the model's response can be.
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=os.environ.get("GROQ_API_KEY"),
    max_tokens=512,   # keep output short to stay within TPM limits
)

# bind_tools() tells the model which tools exist and how to call them
llm_with_tools = llm.bind_tools(ALL_TOOLS)


# ---------------------------------------------------------------------------
# Graph nodes — each is a plain function that does one step of the agent's work
# ---------------------------------------------------------------------------

def load_memory_node(state: AgentState) -> dict:
    """Run once at the start: load this user's saved preferences and add them
    to the conversation as a system message so the agent knows the user's
    diet, budget, travel style, etc. before it starts talking."""
    preferences = load_preferences(state["user_id"])

    if preferences:
        # Wrap in a SystemMessage so LangGraph appends it to the conversation
        preference_message = SystemMessage(content=preferences)
        return {"messages": [preference_message]}
    else:
        # No preferences saved yet — return an empty message list (do nothing)
        return {"messages": []}


def agent_node(state: AgentState) -> dict:
    """Call the LLM with the current conversation history.
    The LLM will either give a final text answer or request a tool call.
    Retries automatically on rate-limit (429) errors."""
    import time

    # Before calling the LLM, check if the conversation has gotten too long.
    # summarize_if_long() compresses old messages into a summary if needed.
    messages = summarize_if_long(state["messages"], llm)

    # Retry up to 3 times on rate-limit errors
    for attempt in range(3):
        try:
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 45 * (attempt + 1)   # 45s, 90s, 135s
                print(f"  [Rate limit] Waiting {wait}s before retry {attempt + 1}/3...")
                time.sleep(wait)
            else:
                raise   # non-rate-limit errors bubble up immediately

    # Final attempt after retries
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def save_memory_node(state: AgentState) -> dict:
    """Run once at the end of each turn: scan the conversation for any new user
    preferences (diet, budget, travel style, etc.) and save them for future sessions."""
    extract_and_save(state["messages"], state["user_id"], llm)
    # Return empty messages — this node doesn't add anything to the conversation
    return {"messages": []}


# ---------------------------------------------------------------------------
# Routing — decides which node runs after the agent responds
# ---------------------------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """If the agent's last message requests a tool call, go run the tools.
    Otherwise the agent is done — save memory and end."""
    last_message = state["messages"][-1]

    # hasattr() checks if the attribute exists before we try to read it
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "save_memory"   # no tool calls = the agent gave its final answer


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

# Open a SQLite database for saving conversation state between runs.
# check_same_thread=False lets LangGraph use the connection from multiple threads.
db_connection = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
checkpointer  = SqliteSaver(db_connection)

graph_builder = StateGraph(AgentState)

# Register all four nodes: name -> function
graph_builder.add_node("load_memory", load_memory_node)
graph_builder.add_node("agent",       agent_node)
graph_builder.add_node("tools",       ToolNode(ALL_TOOLS))   # auto-dispatches tool calls
graph_builder.add_node("save_memory", save_memory_node)

# Define the order of execution
graph_builder.set_entry_point("load_memory")            # always start here
graph_builder.add_edge("load_memory", "agent")          # then run the agent

# After the agent runs, call should_continue() to decide the next step
graph_builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "save_memory": "save_memory"},
)

# After tools run, go back to the agent to read and process the tool result
graph_builder.add_edge("tools", "agent")

# After saving memory, the turn is complete
graph_builder.add_edge("save_memory", END)

# compile() finalises the graph and attaches the checkpointer
graph = graph_builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Interactive chat loop
# ---------------------------------------------------------------------------

def chat(user_id="traveller_01", thread_id="session_01"):
    """Start an interactive multi-turn conversation with the travel agent.

    The conversation is saved to SQLite after each turn, so you can stop
    the script and restart it with the same thread_id to continue where you left off.

    Commands you can type during the chat:
      quit   — end the session
      new    — start a fresh conversation (new thread ID, same user)
      prefs  — show this user's currently saved preferences
    """
    # config is passed to graph.invoke() to link this turn to the correct saved state
    config         = {"configurable": {"thread_id": thread_id}}
    system_message = SystemMessage(content=SYSTEM_PROMPT)

    print("\n" + "=" * 60)
    print("Travel Guide Agent — Week 2")
    print("    User: " + user_id + "  |  Thread: " + thread_id)
    print("    Commands: quit | new | prefs")
    print("=" * 60)

    # Show any saved preferences at the start so the user knows the agent remembers them
    saved_preferences = load_preferences(user_id)
    if saved_preferences:
        print("\n[Memory loaded]\n" + saved_preferences + "\n")
    else:
        print("\n[No saved preferences yet — tell me about yourself as we chat!]\n")

    # The main loop — keeps running until the user types quit/exit/bye
    while True:
        try:
            user_input = input("You: ").strip()   # .strip() removes leading/trailing whitespace
        except EOFError:
            # EOFError happens if the input stream closes (e.g. piped input ends)
            print("\n[Session ended]")
            break
        except KeyboardInterrupt:
            # KeyboardInterrupt happens when the user presses Ctrl+C
            print("\n[Session ended]")
            break

        # Skip blank inputs — just ask again
        if not user_input:
            continue

        # Check for special commands before sending the message to the agent
        if user_input.lower() == "quit" or user_input.lower() == "exit" or user_input.lower() == "bye":
            print("Goodbye! Safe travels.")
            break

        if user_input.lower() == "new":
            # uuid.uuid4() generates a random unique ID; [:8] keeps only 8 characters
            thread_id = str(uuid.uuid4())[:8]
            config    = {"configurable": {"thread_id": thread_id}}
            print("[Started new thread: " + thread_id + "]")
            continue

        if user_input.lower() == "prefs":
            current_prefs = load_preferences(user_id)
            if current_prefs:
                print(current_prefs)
            else:
                print("[No preferences saved yet]")
            continue

        # Send the user's message through the full LangGraph pipeline
        try:
            result = graph.invoke(
                {
                    "messages": [system_message, HumanMessage(content=user_input)],
                    "user_id":  user_id,
                },
                config,
            )
        except Exception as error:
            print("[Error: " + str(error) + "]")
            continue

        # Walk through all messages in order and print tool calls + results
        # This shows the agent's reasoning steps, matching the Week 1 output style.
        from langchain_core.messages import ToolMessage
        for msg in result["messages"]:
            # AI message that contains tool call requests
            if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    # Format: [TOOL] tool_name(arg="value")
                    args_str = ", ".join(k + "=" + repr(v) for k, v in tc["args"].items())
                    print("  [TOOL] " + tc["name"] + "(" + args_str + ")")

            # Tool result message
            elif isinstance(msg, ToolMessage):
                # Truncate long results so they don't flood the terminal
                result_text = str(msg.content)
                if len(result_text) > 300:
                    result_text = result_text[:300] + "..."
                # Indent each line of the result
                indented = "\n         ".join(result_text.splitlines())
                print("  [RES]  " + indented)

        # Find and print the agent's final reply.
        # Walk backwards (newest to oldest) to find the most recent final answer.
        messages_newest_first = list(reversed(result["messages"]))
        for msg in messages_newest_first:
            # Skip if it's not an AI message
            if not isinstance(msg, AIMessage):
                continue
            # Skip if there is no text content
            if not msg.content:
                continue
            # Skip if it's a tool-call request (not a final answer)
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                continue

            # This is the final answer — print it and stop looking
            print("\nAgent: " + msg.content + "\n")
            break



# ---------------------------------------------------------------------------
# Entry point — read command-line arguments and start the chat
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # sys.argv is the list of command-line arguments: [script_name, arg1, arg2, ...]
    # If no argument was given, use the default value after "else"
    if len(sys.argv) > 1:
        user_id = sys.argv[1]
    else:
        user_id = "traveller_01"

    if len(sys.argv) > 2:
        thread_id = sys.argv[2]
    else:
        thread_id = "session_01"

    chat(user_id=user_id, thread_id=thread_id)

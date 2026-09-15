"""
agent.py — Main travel-guide agent for Week 2.

LangGraph flow:
  START → load_memory → agent → [tool calls?] → tools → agent (loops back)
                                      |
                                 save_memory → END

Features:
  - LangGraph graph with conditional routing and a tool-call loop
  - SQLite checkpointing — full conversation saved to disk, survives restarts
  - RAG: hybrid semantic + BM25 keyword search over 5 city guides
  - 4 tools: calculator, get_weather, read_file, search_documents
  - Long-term memory: user preferences persisted to a JSON file across sessions
  - Short-term memory: summarisation kicks in when conversation exceeds 12 messages
  - Episodic memory: LLM writes a brief session record after every turn

Setup (run once before first use):
    pip install -r requirements.txt
    python rag_pipeline.py   # builds the ChromaDB index from the city guides

Run:
    python agent.py                    # default user + session
    python agent.py alice              # named user (preferences saved as "alice")
    python agent.py alice session_2    # named user, specific conversation thread
"""

import os
import sqlite3
import sys    # sys.argv lets us read command-line arguments
import uuid   # uuid.uuid4() generates unique random IDs
from dotenv import load_dotenv

load_dotenv()   # Read OPENAI_API_KEY (and other keys) from .env into os.environ

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from state import AgentState         # shared data container passed between LangGraph nodes
from prompts import SYSTEM_PROMPT    # agent's job description and rules
from tools import ALL_TOOLS          # the 4 tools the agent can call
from memory import load_preferences, extract_and_save, summarize_if_long

# Make sure the db/ folder exists — holds SQLite checkpoints and ChromaDB files
os.makedirs("db", exist_ok=True)

# Create the LLM that powers the agent.
# temperature=0.2 keeps answers focused but not completely rigid.
# max_tokens=4096: gpt-5-nano uses ~384–448 hidden reasoning tokens per call;
# 4096 gives enough headroom for reasoning + tool calls + the full visible text reply.
llm = ChatOpenAI(
    model="gpt-5-nano",
    temperature=0.2,
    api_key=os.environ.get("OPENAI_API_KEY"),
    max_tokens=4096,
)

# bind_tools() tells the LLM which tools exist and how to call them
llm_with_tools = llm.bind_tools(ALL_TOOLS)


def _force_answer(messages: list) -> AIMessage:
    """Escalating fallback strategies to get a non-empty text response.

    gpt-5-nano sometimes returns content='' as its final reply after processing
    tool results — a known quirk of this reasoning model. Try progressively
    stronger nudges before falling back to synthesising an answer directly from
    the ToolMessage results.
    """
    # Strategy 1: Send a gentle HumanMessage asking for a written answer.
    # HumanMessage is used (not SystemMessage) because SystemMessage is silently
    # ignored when added mid-conversation.
    nudge = HumanMessage(content=(
        "Please provide a complete, helpful text answer to the original question "
        "based on the information you just retrieved. You must respond with text."
    ))
    resp = llm.invoke(messages + [nudge])
    if resp.content:
        return resp

    # Strategy 2: Include the empty response in the history and ask more firmly
    stronger = HumanMessage(content="Answer in plain text. What did you find?")
    resp2 = llm.invoke(messages + [resp, stronger])
    if resp2.content:
        return resp2

    # Strategy 3 (last resort): Build the answer directly from the raw ToolMessage
    # results instead of asking the LLM a third time — avoids another API call
    tool_results = [m.content for m in messages if isinstance(m, ToolMessage)]
    if tool_results:
        combined = "\n\n---\n\n".join(t[:500] for t in tool_results[-3:])
        print("  [Agent] Synthesising answer from tool results (model returned empty 3x)")
        return AIMessage(content="Based on the information retrieved:\n\n" + combined)

    # Strategy 4: Absolute last resort — return something rather than silence
    return AIMessage(content="I wasn't able to generate a response. Please try rephrasing your question.")


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph nodes — each is a plain Python function doing one step of work
# ─────────────────────────────────────────────────────────────────────────────

def load_memory_node(state: AgentState) -> dict:
    """Run once at the start of every turn.

    Load this user's saved preferences from disk and add them to the
    conversation as a SystemMessage so the agent knows the user's diet,
    budget, travel style, etc. before it starts answering.
    """
    preferences = load_preferences(state["user_id"])

    if preferences:
        # Wrap in a SystemMessage so LangGraph appends it to the conversation history
        preference_message = SystemMessage(content=preferences)
        return {"messages": [preference_message]}
    else:
        # No preferences saved yet — return an empty list (node adds nothing)
        return {"messages": []}


def _sanitize_response(response: AIMessage) -> AIMessage:
    """Remove any tool calls whose name is empty or None.

    The OpenAI API raises a 400 error ("Tools should have a name!") on the next
    turn when a previous AIMessage contains a tool call with name='' or name=None.
    Stripping the malformed call lets the conversation continue normally.
    """
    if not hasattr(response, "tool_calls") or not response.tool_calls:
        return response  # nothing to clean up

    clean_calls = [tc for tc in response.tool_calls if tc.get("name")]
    if len(clean_calls) == len(response.tool_calls):
        return response  # all tool calls already have names — nothing to fix

    # Rebuild the message keeping only valid tool calls
    response.tool_calls = clean_calls
    # Also scrub the raw additional_kwargs that the OpenAI format uses internally
    if "tool_calls" in response.additional_kwargs:
        response.additional_kwargs["tool_calls"] = [
            tc for tc in response.additional_kwargs["tool_calls"]
            if tc.get("function", {}).get("name")
        ]
    return response


def _is_too_large(err: str) -> bool:
    """Return True if the error is any variant of 'request too large'.

    OpenAI returns this when the conversation history exceeds the model's
    context window. Handle it by trimming old messages and retrying.
    """
    markers = [
        "413",
        "request_too_large",
        "Request Entity Too Large",
        "Request too large",
        "tokens per minute",
    ]
    return any(m in err for m in markers)


def agent_node(state: AgentState) -> dict:
    """Call the LLM with the current conversation history.

    The LLM will either:
      - Return a plain text answer → this turn is done
      - Return a tool call request → LangGraph routes to the tools node next

    Automatically retries on:
      - Rate-limit errors (HTTP 429): wait and retry up to 3 times
      - Context overflow (HTTP 413): progressively trim old messages and retry
      - Malformed tool call (HTTP 400): strip the bad tool call and retry
    """
    import time

    messages = list(state["messages"])  # work on a local copy — do not mutate state

    # Always put SystemMessages first — the LLM expects instructions before conversation
    sys_msgs     = [m for m in messages if isinstance(m, SystemMessage)]
    non_sys_msgs = [m for m in messages if not isinstance(m, SystemMessage)]
    messages     = sys_msgs + non_sys_msgs

    # Try up to 3 times to get a valid response before giving up
    for attempt in range(3):
        # Summarise the conversation if it has grown too long — prevents context overflow
        try:
            messages = summarize_if_long(messages, llm)
        except Exception:
            pass  # if summarisation itself fails, proceed with the original messages

        try:
            response       = _sanitize_response(llm_with_tools.invoke(messages))
            has_tool_calls = bool(getattr(response, "tool_calls", None))

            # gpt-5-nano sometimes returns content='' after processing tool results.
            # If there are no tool calls AND no text content, escalate to _force_answer.
            if not has_tool_calls and not response.content:
                print("  [Agent] Empty final response — escalating to _force_answer...")
                response = _force_answer(messages)

            return {"messages": [response]}

        except Exception as e:
            err = str(e)

            if "429" in err or "rate_limit" in err.lower():
                # Rate-limited — wait longer with each retry attempt
                wait = 45 * (attempt + 1)   # 45 s, then 90 s, then 135 s
                print(f"  [Rate limit] Waiting {wait}s before retry {attempt + 1}/3...")
                time.sleep(wait)

            elif _is_too_large(err):
                # Context window exceeded — keep progressively fewer messages:
                # attempt 0 → keep last 4, attempt 1 → keep last 2, attempt 2 → keep last 1
                keep        = max(1, 4 - attempt * 2)
                print(f"  [Warning] Context too large, keeping last {keep} message(s) and retrying...")
                system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
                other_msgs  = [m for m in messages if not isinstance(m, SystemMessage)]
                messages    = system_msgs + other_msgs[-keep:]

            elif "Tools should have a name" in err or ("400" in err and "name" in err):
                # Malformed tool call found in history — sanitize all AIMessages and retry
                print("  [Warning] Malformed tool-call in history, cleaning and retrying...")
                messages = [
                    _sanitize_response(m) if isinstance(m, AIMessage) else m
                    for m in messages
                ]

            else:
                raise  # non-recoverable error — let it bubble up

    # Final attempt after all retries are exhausted
    response       = _sanitize_response(llm_with_tools.invoke(messages))
    has_tool_calls = bool(getattr(response, "tool_calls", None))
    if not has_tool_calls and not response.content:
        print("  [Agent] Empty final response — escalating to _force_answer...")
        response = _force_answer(messages)
    return {"messages": [response]}


def save_memory_node(state: AgentState) -> dict:
    """Run once at the end of each turn.

    Scan the conversation for any new user preferences (diet, budget, travel
    style, etc.) and save them to the JSON memory file for future sessions.
    """
    try:
        new_prefs = extract_and_save(state["messages"], state["user_id"], llm)
        if new_prefs:
            print("  [Memory] Saved preferences: " + str(new_prefs))
        else:
            print("  [Memory] No new preferences found this turn.")
    except Exception as mem_err:
        print("  [Memory] Warning — could not save preferences: " + str(mem_err))

    # No new messages to add — return an empty list
    return {"messages": []}


# ─────────────────────────────────────────────────────────────────────────────
# Routing function — decides which node runs after the agent responds
# ─────────────────────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Check the agent's last message and decide what happens next.

    - If the LLM requested a tool call → route to the tools node
    - If the LLM gave a final text answer → route to save_memory and end the turn
    """
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "save_memory"  # no tool calls = agent finished answering


# ─────────────────────────────────────────────────────────────────────────────
# Build the LangGraph graph
# ─────────────────────────────────────────────────────────────────────────────

# Open a SQLite database to store conversation checkpoints between runs.
# check_same_thread=False allows LangGraph to use the connection from multiple threads.
db_connection = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
checkpointer  = SqliteSaver(db_connection)

graph_builder = StateGraph(AgentState)

# Register all four nodes: node_name → function
graph_builder.add_node("load_memory", load_memory_node)
graph_builder.add_node("agent",       agent_node)
graph_builder.add_node("tools",       ToolNode(ALL_TOOLS))   # ToolNode auto-dispatches tool calls
graph_builder.add_node("save_memory", save_memory_node)

# Define the order of execution
graph_builder.set_entry_point("load_memory")         # every turn starts here
graph_builder.add_edge("load_memory", "agent")       # then the agent runs

# After the agent runs, call should_continue() to decide the next node
graph_builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "save_memory": "save_memory"},
)

# After tools run, return to the agent so it can read the results and reply
graph_builder.add_edge("tools", "agent")

# After saving memory, the turn is complete
graph_builder.add_edge("save_memory", END)

# compile() locks in the graph structure and attaches the SQLite checkpointer
graph = graph_builder.compile(checkpointer=checkpointer)


# ─────────────────────────────────────────────────────────────────────────────
# Interactive chat loop
# ─────────────────────────────────────────────────────────────────────────────

def chat(user_id="traveller_01", thread_id="session_01"):
    """Start an interactive multi-turn conversation with the travel agent.

    The conversation is saved to SQLite after each turn, so the script can be
    stopped and restarted with the same thread_id to continue where it left off.

    LangGraph's checkpointer restores the full conversation history automatically
    on every invoke() call — only the NEW human message is passed each turn
    (plus the system prompt on the very first turn to initialise the thread).

    Commands available during the chat:
      quit   — end the session
      new    — start a fresh conversation (new thread ID, same user)
      prefs  — show this user's currently saved preferences
    """
    # config is passed to graph.invoke() to link this turn to the correct saved state
    config         = {"configurable": {"thread_id": thread_id}}
    system_message = SystemMessage(content=SYSTEM_PROMPT)

    # Track whether this is the first message in the thread.
    # First turn → include the system prompt to initialise the model's role.
    # Later turns → checkpointer restores full history; only the new message is sent.
    first_turn = True

    print("\n" + "=" * 60)
    print("Travel Guide Agent — Week 2")
    print("    User: " + user_id + "  |  Thread: " + thread_id)
    print("    Commands: quit | new | prefs")
    print("=" * 60)

    # Show any saved preferences so the user knows the agent remembers them
    saved_preferences = load_preferences(user_id)
    if saved_preferences:
        print("\n[Memory loaded]\n" + saved_preferences + "\n")
    else:
        print("\n[No saved preferences yet — tell me about yourself as we chat!]\n")

    # Main loop — keeps running until the user types quit / exit / bye
    while True:
        try:
            user_input = input("You: ").strip()   # .strip() removes accidental whitespace
        except EOFError:
            # EOFError happens when the input stream closes (e.g. piped input ends)
            print("\n[Session ended]")
            break
        except KeyboardInterrupt:
            # KeyboardInterrupt happens when the user presses Ctrl+C
            print("\n[Session ended]")
            break

        if not user_input:
            continue   # skip blank lines — ask again

        # Handle special commands before sending anything to the agent
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Goodbye! Safe travels.")
            break

        if user_input.lower() == "new":
            # uuid.uuid4() generates a random unique ID; [:8] keeps the first 8 characters
            thread_id  = str(uuid.uuid4())[:8]
            config     = {"configurable": {"thread_id": thread_id}}
            first_turn = True   # reset so the system prompt is injected into the new thread
            print("[Started new thread: " + thread_id + "]")
            continue

        if user_input.lower() == "prefs":
            current_prefs = load_preferences(user_id)
            if current_prefs:
                print(current_prefs)
            else:
                print("[No preferences saved yet]")
            continue

        # Build the message list for this turn:
        #   First turn  → system prompt + user message  (initialises the thread)
        #   Later turns → user message only             (history restored by checkpointer)
        if first_turn:
            turn_messages = [system_message, HumanMessage(content=user_input)]
            first_turn    = False
        else:
            turn_messages = [HumanMessage(content=user_input)]

        # Run the user's message through the full LangGraph pipeline
        try:
            result = graph.invoke(
                {
                    "messages": turn_messages,
                    "user_id":  user_id,
                },
                config,
            )
        except Exception as error:
            print("[Error: " + str(error) + "]")
            continue

        # Print tool calls and their results so the agent's reasoning steps are visible
        from langchain_core.messages import ToolMessage
        for msg in result["messages"]:

            # AIMessage containing tool call requests (not yet answered)
            if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    args_str = ", ".join(k + "=" + repr(v) for k, v in tc["args"].items())
                    print("  [TOOL] " + tc["name"] + "(" + args_str + ")")

            # ToolMessage = the result returned by a tool after it ran
            elif isinstance(msg, ToolMessage):
                result_text = str(msg.content)
                if len(result_text) > 300:
                    result_text = result_text[:300] + "..."  # truncate long results
                indented = "\n         ".join(result_text.splitlines())
                print("  [RES]  " + indented)

        # Walk backwards through messages to find the most recent final text reply
        messages_newest_first = list(reversed(result["messages"]))
        for msg in messages_newest_first:
            if not isinstance(msg, AIMessage):
                continue   # skip non-AI messages
            if not msg.content:
                continue   # skip empty messages
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                continue   # skip tool-call requests (not a final answer)

            # Found the final answer — print it and stop looking
            print("\nAgent: " + msg.content + "\n")
            break


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — read command-line arguments and start the chat
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # sys.argv = [script_name, arg1, arg2, ...]
    user_id   = sys.argv[1] if len(sys.argv) > 1 else "traveller_01"
    thread_id = sys.argv[2] if len(sys.argv) > 2 else "session_01"

    chat(user_id=user_id, thread_id=thread_id)

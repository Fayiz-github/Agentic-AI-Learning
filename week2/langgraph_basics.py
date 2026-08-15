"""
langgraph_basics.py — Three short demos showing how LangGraph works.

Demo 1: Two nodes connected by a fixed edge. No LLM needed.
Demo 2: A routing function picks which node runs next at runtime.
Demo 3: State is saved to SQLite so conversations survive restarts.

Run:
    python langgraph_basics.py
"""

import os
import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

# Create the db/ folder if it doesn't exist yet
os.makedirs("db", exist_ok=True)

DIVIDER = "=" * 60  # reusable separator line for printed output


# ---------------------------------------------------------------------------
# Demo 1: Two nodes, one fixed edge — greet then say farewell
#
# Key idea: a LangGraph "node" is just a plain Python function.
# It receives the current state dict and returns a dict of changes.
# LangGraph merges the returned dict into the state automatically.
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("DEMO 1 — Trivial graph (two nodes, one fixed edge)")
print(DIVIDER)


# TypedDict defines the shape of our state — here it just holds one string
class SimpleState(TypedDict):
    text: str


def greet_node(state: SimpleState) -> dict:
    print("  [greet_node]   received: '" + state["text"] + "'")
    # Return a dict with the updated "text" value — LangGraph merges this into state
    new_text = state["text"] + " -> [greeted]"
    return {"text": new_text}


def farewell_node(state: SimpleState) -> dict:
    print("  [farewell_node] received: '" + state["text"] + "'")
    new_text = state["text"] + " -> [farewell]"
    return {"text": new_text}


# StateGraph is the "blank canvas" for building the graph
graph_builder_1 = StateGraph(SimpleState)

# Add each node: give it a name and the function that runs when it's visited
graph_builder_1.add_node("greet", greet_node)
graph_builder_1.add_node("farewell", farewell_node)

# set_entry_point tells LangGraph which node to run first
graph_builder_1.set_entry_point("greet")

# add_edge creates a fixed connection: greet always goes to farewell next
graph_builder_1.add_edge("greet", "farewell")

# END is a special LangGraph constant that means "stop the graph here"
graph_builder_1.add_edge("farewell", END)

# compile() locks the graph structure and returns a runnable object
graph1 = graph_builder_1.compile()

# invoke() runs the graph with the given starting state
result1 = graph1.invoke({"text": "Hello"})
print("\n  Final state text: '" + result1["text"] + "'")
print("  The state object passed through both nodes in sequence.")


# ---------------------------------------------------------------------------
# Demo 2: Conditional edge — routing function decides which node runs next
#
# Key idea: instead of a fixed edge, add_conditional_edges() calls a function
# that looks at the state and returns the name of the next node.
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("DEMO 2 — Conditional edge (runtime routing)")
print(DIVIDER)


# This state holds a list of messages AND the routing decision
# Annotated[list, add_messages] tells LangGraph to APPEND new messages
# instead of replacing the whole list each time
class RouterState(TypedDict):
    messages: Annotated[list, add_messages]
    route: str   # will be either "joke" or "fact"


def router_node(state: RouterState) -> dict:
    """Look at the last message and decide whether to send a joke or a fact."""
    # Get the text of the most recent message, lowercased for easy comparison
    text = state["messages"][-1].content.lower()

    joke_keywords = ("joke", "funny", "laugh", "humor", "hilarious")

    # Check if any joke keyword appears in the message
    found_joke_keyword = False
    for word in joke_keywords:
        if word in text:
            found_joke_keyword = True
            break   # no need to keep checking once we find one

    if found_joke_keyword:
        chosen_route = "joke"
    else:
        chosen_route = "fact"

    print("  [router_node]   input='" + state["messages"][-1].content[:40] + "'  -> route='" + chosen_route + "'")

    # Store the routing decision in state so the conditional edge can read it
    return {"route": chosen_route}


def joke_node(state: RouterState) -> dict:
    # AIMessage represents a message coming from the AI assistant
    reply = AIMessage(
        content="Why did the scarecrow win an award? Because he was outstanding in his field!"
    )
    return {"messages": [reply]}


def fact_node(state: RouterState) -> dict:
    reply = AIMessage(
        content="The Eiffel Tower grows about 15 cm taller in summer as the iron expands in the heat."
    )
    return {"messages": [reply]}


def decide_route(state: RouterState) -> str:
    """LangGraph calls this function to decide which node runs next.
    It must return a string matching one of the keys in the mapping dict below."""
    return state["route"]   # returns "joke" or "fact"


graph_builder_2 = StateGraph(RouterState)
graph_builder_2.add_node("router", router_node)
graph_builder_2.add_node("joke", joke_node)
graph_builder_2.add_node("fact", fact_node)
graph_builder_2.set_entry_point("router")

# After "router" runs, call decide_route() to get the next node name.
# The dict maps the returned string to the actual node name.
graph_builder_2.add_conditional_edges(
    "router",
    decide_route,
    {"joke": "joke", "fact": "fact"},
)
graph_builder_2.add_edge("joke", END)
graph_builder_2.add_edge("fact", END)
graph2 = graph_builder_2.compile()

# Test with two questions — one should go to joke, one to fact
test_questions = [
    "Tell me something funny — I need a laugh!",
    "Tell me an interesting travel fact.",
]

for question in test_questions:
    # route="" is the initial value; router_node will overwrite it
    result = graph2.invoke({"messages": [HumanMessage(content=question)], "route": ""})
    print("\n  Q: " + question)
    # [-1] gets the last message in the list (the AI's reply)
    print("  A: " + result["messages"][-1].content)


# ---------------------------------------------------------------------------
# Demo 3: Checkpointing — save state to SQLite and resume later
#
# Key idea: pass a checkpointer to compile() and a thread_id to invoke().
# LangGraph saves state after every node. The next invoke() with the same
# thread_id automatically restores that state — giving multi-turn conversations
# without any manual state management.
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("DEMO 3 — Checkpointing (save and resume conversation state)")
print(DIVIDER)


# This state only holds the message list — no other fields needed
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def echo_node(state: ChatState) -> dict:
    """Echo the last message back and report the total turn count."""
    user_text = state["messages"][-1].content

    # Integer division (//) by 2 because each turn adds 2 messages (user + AI)
    turn_number = len(state["messages"]) // 2

    reply = AIMessage(content="Echo #" + str(turn_number) + ": '" + user_text + "'")
    return {"messages": [reply]}


# Open a SQLite database file for storing checkpoints.
# check_same_thread=False is required so LangGraph can use the connection across threads.
db_connection = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)

# SqliteSaver wraps the connection and handles saving/loading state automatically
checkpointer = SqliteSaver(db_connection)

graph_builder_3 = StateGraph(ChatState)
graph_builder_3.add_node("echo", echo_node)
graph_builder_3.set_entry_point("echo")
graph_builder_3.add_edge("echo", END)

# Passing checkpointer= here enables automatic state saving after every node
graph3 = graph_builder_3.compile(checkpointer=checkpointer)

# thread_id is like a conversation ID — all turns with the same ID share saved state
THREAD = {"configurable": {"thread_id": "demo3-conversation"}}

# Turn 1
result_turn1 = graph3.invoke({"messages": [HumanMessage(content="First message")]}, THREAD)
print("\n  Turn 1 reply : " + result_turn1["messages"][-1].content)
print("  Messages in state: " + str(len(result_turn1["messages"])))

# Turn 2 — LangGraph automatically loads Turn 1's saved state from the checkpoint
result_turn2 = graph3.invoke({"messages": [HumanMessage(content="Second message")]}, THREAD)
print("\n  Turn 2 reply : " + result_turn2["messages"][-1].content)
print("  Messages in state: " + str(len(result_turn2["messages"])) + "  <- history is growing!")

# Turn 3 — create a BRAND NEW graph object (simulates a process restart)
# It uses the same database file, so all history is still recovered
fresh_connection   = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
fresh_checkpointer = SqliteSaver(fresh_connection)
graph3_fresh       = graph_builder_3.compile(checkpointer=fresh_checkpointer)

result_turn3 = graph3_fresh.invoke(
    {"messages": [HumanMessage(content="Third message — fresh graph object")]},
    THREAD,
)
print("\n  Turn 3 reply : " + result_turn3["messages"][-1].content)
print("  Messages in state: " + str(len(result_turn3["messages"])) + "  <- state loaded from SQLite!")
print("\n  Even though graph3_fresh is a brand new Python object,")
print("  it restored the full conversation history from disk using the thread_id.")

print("\n[Day 1 complete]  SQLite checkpoint saved to db/checkpoints.sqlite")

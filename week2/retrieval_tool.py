"""
retrieval_tool.py — Retrieval as an agent tool + cross-encoder reranking.

Demonstrates:
  1. search_documents used as a LangGraph tool — the agent decides when to call it
  2. Queries where the agent SHOULD search (destination-specific questions)
  3. Queries where the agent should NOT search (general knowledge, maths)
  4. Cross-encoder reranking: retrieve 15 candidates cheaply, then rerank precisely

Prerequisite: run rag_pipeline.py first to build the ChromaDB index.

Run:
    python retrieval_tool.py
"""

import os
import sqlite3
from dotenv import load_dotenv

load_dotenv()   # reads GROQ_API_KEY from the .env file

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from state import AgentState
from tools import ALL_TOOLS        # all 4 tools including search_documents
from prompts import SYSTEM_PROMPT  # the agent's instructions

os.makedirs("db", exist_ok=True)
DIVIDER = "=" * 60

# Set up the LLM with all four tools bound to it
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=os.environ.get("GROQ_API_KEY"),
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)

# Wrap the system prompt so LangGraph treats it as an instruction message
system_message = SystemMessage(content=SYSTEM_PROMPT)


def agent_node(state: AgentState) -> dict:
    """Send the conversation history to the LLM and get its response."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """If the model wants to call a tool, go to 'tools'. Otherwise stop."""
    last_message = state["messages"][-1]
    # hasattr() safely checks if the attribute exists before reading it
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# Open a SQLite database for saving conversation checkpoints
db_connection = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
checkpointer  = SqliteSaver(db_connection)

# Build the agent graph — same structure as Day 2
graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(ALL_TOOLS))
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "agent")   # after a tool runs, go back to the agent
graph = graph_builder.compile(checkpointer=checkpointer)


def run_and_show(query, thread_id):
    """Run one query through the agent, then print which tools were called and the answer."""
    print("\n  Q: " + query)

    # Each query needs its own thread_id so conversation histories don't mix
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {
            "messages": [system_message, HumanMessage(content=query)],
            "user_id":  "test_user",
        },
        config,
    )

    # Walk through all messages to collect the names of tools the agent called
    tools_used = []
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tools_used.append(tool_call["name"])

    if tools_used:
        print("  Tools called: " + str(tools_used))
    else:
        print("  No tools called (answered from training data)")

    # Find the agent's final text reply by walking backwards through messages
    messages_newest_first = list(reversed(result["messages"]))
    for msg in messages_newest_first:
        # Only AI messages contain final answers
        if not isinstance(msg, AIMessage):
            continue
        # Skip if there is no text content
        if not msg.content:
            continue
        # Skip if it's a tool-call request (not a final answer)
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            continue

        # This is the final answer — print it (truncated if very long)
        answer = msg.content.replace("\n", " ")   # flatten to one line
        if len(answer) > 200:
            print("  Answer: " + answer[:200] + "...")
        else:
            print("  Answer: " + answer)
        break   # stop after the most recent final answer


# ---------------------------------------------------------------------------
# Test 1: Questions that require searching the city guide corpus
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("TEST 1 — Does the agent search when it should?")
print("(These questions should trigger search_documents)")
print(DIVIDER)

SHOULD_SEARCH = [
    "Which beaches in South Goa are best for families with children?",
    "What is Golden Gai in Tokyo and where exactly is it?",
    "What is vada pav and where should I eat it in Mumbai?",
]

for i in range(len(SHOULD_SEARCH)):
    query = SHOULD_SEARCH[i]
    run_and_show(query, "day4-search-" + str(i))


# ---------------------------------------------------------------------------
# Test 2: Questions the agent should answer WITHOUT searching the corpus
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("TEST 2 — Does the agent avoid unnecessary searches?")
print("(These should use calculator / get_weather / no tool at all)")
print(DIVIDER)

SHOULD_NOT_SEARCH = [
    "What is the capital of France?",
    "Convert 100 EUR to USD at a rate of 1.08 — how much is that?",
    "What is the current weather in Mumbai right now?",
]

for i in range(len(SHOULD_NOT_SEARCH)):
    query = SHOULD_NOT_SEARCH[i]
    run_and_show(query, "day4-nosearch-" + str(i))


# ---------------------------------------------------------------------------
# Reranking demo: two-stage retrieval
#
# Problem: semantic search (bi-encoder) is fast but approximate.
# The bi-encoder embeds query and passages SEPARATELY, so it misses
# some fine-grained relationships between them.
#
# Solution: after getting 15 candidates quickly with the bi-encoder,
# run a cross-encoder on just those 15 results. The cross-encoder reads
# the query and each passage TOGETHER, giving a much more accurate score.
# It's too slow to run on the whole corpus, but very fast on just 15 texts.
# ---------------------------------------------------------------------------

print("\n" + DIVIDER)
print("RERANKING DEMO — Cross-encoder re-scores bi-encoder candidates")
print(DIVIDER)

RERANK_QUERY   = "Best street food to try when visiting Mumbai"
NUM_CANDIDATES = 15

try:
    # Import here so the script doesn't crash at the top if these aren't installed
    import chromadb as _chroma
    from sentence_transformers import SentenceTransformer, CrossEncoder

    # Load both models
    embed_model   = SentenceTransformer("all-MiniLM-L6-v2")
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Connect to the ChromaDB collection that day3_rag_pipeline.py created
    chroma_client = _chroma.PersistentClient(path="db/chroma")
    collection    = chroma_client.get_collection("city_guides")

    # Stage 1 — bi-encoder: fast retrieval of 15 candidates
    query_embedding = embed_model.encode(RERANK_QUERY).tolist()
    candidates      = collection.query(
        query_embeddings=[query_embedding],
        n_results=NUM_CANDIDATES,
        include=["documents", "metadatas"],
    )
    # [0] because ChromaDB returns lists-of-lists (one per query sent)
    candidate_docs  = candidates["documents"][0]
    candidate_metas = candidates["metadatas"][0]

    print("\n  Query: '" + RERANK_QUERY + "'")
    print("\n  Before reranking — top 3 of " + str(NUM_CANDIDATES) + " (bi-encoder order):")
    for i in range(min(3, len(candidate_docs))):
        city = candidate_metas[i]["city"]
        print("    " + str(i + 1) + ". [" + city + "] " + candidate_docs[i][:100] + "...")

    # Stage 2 — cross-encoder: accurate reranking of the 15 candidates.
    # predict() takes a list of (query, passage) pairs and returns a score for each.
    query_doc_pairs = []
    for doc in candidate_docs:
        query_doc_pairs.append((RERANK_QUERY, doc))

    rerank_scores = cross_encoder.predict(query_doc_pairs)

    # Sort the candidate indices by their cross-encoder score, highest first
    all_indices = list(range(len(rerank_scores)))

    def get_rerank_score(index):
        return rerank_scores[index]

    ranked_indices = sorted(all_indices, key=get_rerank_score, reverse=True)

    print("\n  After reranking — top 3 of " + str(NUM_CANDIDATES) + " (cross-encoder order):")
    for rank in range(min(3, len(ranked_indices))):
        idx   = ranked_indices[rank]
        city  = candidate_metas[idx]["city"]
        score = round(float(rerank_scores[idx]), 3)   # float() converts numpy float to Python float
        print("    " + str(rank + 1) + ". [" + city + "] score=" + str(score) + "  " + candidate_docs[idx][:100] + "...")

    print("\n  Summary:")
    print("  Bi-encoder:   embeds query and passage SEPARATELY -> fast but approximate")
    print("  Cross-encoder: reads query + passage TOGETHER     -> slower but much more accurate")
    print("  Best practice: retrieve broadly with bi-encoder, rerank precisely with cross-encoder.")

except Exception as error:
    print("\n  (Reranking demo skipped: " + str(error) + ")")
    print("  Ensure day3_rag_pipeline.py has been run first.")

print("\n[Day 4 complete]")

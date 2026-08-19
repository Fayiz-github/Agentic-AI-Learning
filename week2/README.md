# Week 2 — State, Memory & Retrieval

A document-grounded Q&A travel-guide agent built with **LangGraph**, **ChromaDB RAG**,
and **persistent user memory**. Covers Paris, Tokyo, Goa, New York, and Mumbai.

## Relationship to Week 1

| Concern | Week 1 | Week 2 |
|---|---|---|
| Framework | Raw Groq API loop | LangGraph StateGraph |
| Memory | None — stateless | Short-term + long-term + episodic |
| Knowledge | Model training data | RAG over city-guide corpus |
| Tools | 3 (calc, weather, file) | 4 (+ `search_documents`) |
| Persistence | None | SQLite checkpoints + JSON prefs |

## Project Structure

```
week2/
├── .env                        ← GROQ_API_KEY (same as week1)
├── requirements.txt
│
├── data/city_guides/           ← RAG corpus (~600 words each)
│   ├── paris.txt
│   ├── tokyo.txt
│   ├── goa.txt
│   ├── new_york.txt
│   └── mumbai.txt
│
├── db/                         ← created at runtime
│   ├── chroma/                 ← ChromaDB vector store
│   ├── checkpoints.sqlite      ← LangGraph conversation state
│   └── user_memory.json        ← long-term user preferences
│
├── state.py                    ← AgentState TypedDict
├── prompts.py                  ← system prompt
├── tools.py                    ← all 4 tools (incl. search_documents)
│
├── day1_langgraph_basics.py    ← trivial graph → conditional edge → checkpointing
├── day2_agent_langgraph.py     ← Week 1 agent ported to LangGraph + comparison
├── day3_rag_pipeline.py        ← chunk → embed → store → semantic + hybrid search
├── day4_retrieval_tool.py      ← retrieval as tool + cross-encoder reranking
├── day5_memory.py              ← all 3 memory types + demo
│
├── agent.py                    ← FINAL DELIVERABLE — run this
└── memory_schema.md            ← design document with justifications
```

## Setup (one time)

```powershell
# Install dependencies
pip install -r requirements.txt

# Build the ChromaDB index (downloads ~80 MB model on first run)
python day3_rag_pipeline.py
```

## Running the Daily Scripts

Run each in order — they build on each other:

```powershell
# Day 1 — LangGraph mechanics (no LLM calls)
python day1_langgraph_basics.py

# Day 2 — Week 1 agent ported to LangGraph
python day2_agent_langgraph.py

# Day 3 — RAG pipeline (MUST run before Day 4 and agent.py)
python day3_rag_pipeline.py

# Day 4 — Retrieval as a tool + reranking
python day4_retrieval_tool.py

# Day 5 — Memory design and demonstration
python day5_memory.py
```

## Running the Final Agent

```powershell
# Default user
python agent.py

# Named user (preferences saved and loaded under this name)
python agent.py alice

# Named user + specific conversation thread (state restored from SQLite)
python agent.py alice session_2
```

### Agent REPL commands

| Command | Action |
|---|---|
| `quit` / `exit` | End the session |
| `new` | Start a fresh conversation thread (same user, new thread_id) |
| `prefs` | Display this user's saved preferences |

### Example conversation

```
You: I'm vegetarian and I'm travelling to Goa with my partner next March.

Agent: March is perfect for Goa — peak season, warm and dry. For vegetarian
       travellers, South Goa is ideal: Palolem and Agonda have excellent options...
       [searches city_guides corpus]

You: Which beach is quieter?

Agent: Agonda is the quieter of the two — it also has nesting sea turtles in March...

-- [End session, restart] --

python agent.py alice session_2

[Memory loaded]
  - diet: vegetarian
  - travel_companions: partner

You: What vegetarian food should I try in Goa?

Agent: As a vegetarian, you'll be well catered for in Goa. The fish-curry-rice...
       [applies vegetarian preference without being asked again]
```

## Architecture

```
START
  │
load_memory_node    ← load_preferences(user_id) → inject as SystemMessage
  │
agent_node          ← llm.bind_tools(ALL_TOOLS).invoke(messages)
  │
[conditional edge]
  ├── tool_calls? ──→ ToolNode ──→ back to agent_node
  └── no tools?  ──→ save_memory_node ──→ END
                       ↑ extract_and_save(messages, user_id)
```

## Memory Design Summary

| Type | Storage | Access |
|---|---|---|
| Short-term | SQLite (LangGraph checkpoint) | Every turn |
| Long-term | JSON file keyed by user_id | Session start/end |
| Episodic | JSON list (rolling 20) | Session end (write) |

See [memory_schema.md](memory_schema.md) for full design rationale.

## Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Graph framework, checkpointing |
| `langchain-groq` | Groq-compatible ChatGroq model |
| `chromadb` | Vector store (local, file-backed) |
| `sentence-transformers` | Local embeddings + cross-encoder reranking |
| `rank-bm25` | Keyword search for hybrid retrieval |
| `groq` | Underlying Groq API client |
| `python-dotenv` | `.env` file loading |

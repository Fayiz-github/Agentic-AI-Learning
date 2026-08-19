# Memory Schema Design — Week 2

## Overview

The agent maintains three distinct memory types. Each is a different storage
problem with a different access pattern. They are designed separately rather
than stuffed into a single structure.

---

## Memory Type 1: Short-term (Conversation History)

### What it is
The current session's message list — every turn the user and agent exchange.

### Storage
**In-memory Python list**, persisted to **SQLite** via LangGraph's `SqliteSaver`
checkpointer (written automatically after every node execution).

### Schema
```
AgentState.messages: list[AnyMessage]   # LangGraph managed
```
Each element is a LangChain message object:
- `SystemMessage`   — injected instructions and memory summaries
- `HumanMessage`    — user turns
- `AIMessage`       — model turns (may contain tool_calls)
- `ToolMessage`     — tool execution results

### Access pattern
- **Read**: every time `agent_node` calls the LLM (every turn)
- **Write**: every turn (new messages appended via `add_messages` reducer)

### Long-conversation strategy: summarisation
When the non-system message count exceeds `MAX_MESSAGES = 12`:
1. Keep the most recent 6 messages verbatim (tail)
2. Send the older messages to the LLM with a summarisation prompt
3. Replace them with a single `SystemMessage("[Summary of earlier conversation]: …")`

**Why this number?** 12 messages ≈ 6 exchanges — enough context for coherent
conversation without approaching the 8K token limit of llama-3.3-70b-versatile
(which reserves tokens for tool outputs and the final answer).

**Why summarise rather than truncate?** Truncation loses information. Summarisation
preserves key facts (e.g., "user asked about vegetarian food in Goa") which the
agent needs to stay coherent.

### Justification
SQLite is the right backend because:
- It is zero-infrastructure (a file, not a server)
- LangGraph's `SqliteSaver` supports it natively
- Thread IDs map naturally to SQL primary keys
- A crashed process can resume from the last checkpoint without data loss

---

## Memory Type 2: Long-term (User Preferences)

### What it is
Facts about the user that persist across all sessions indefinitely — diet,
travel style, companions, budget, dislikes.

### Storage
**JSON file** (`db/user_memory.json`), keyed by `user_id`.

### Schema
```json
{
  "alice": {
    "preferences": {
      "diet":               "vegetarian",
      "travel_companions":  "partner and 3-year-old child",
      "crowd_preference":   "avoids crowded tourist spots",
      "daily_budget_usd":   "80",
      "travel_style":       "relaxed, culture-focused"
    },
    "episodes": [...]
  }
}
```

### Access pattern
- **Read**: once per session, at `load_memory_node` (graph START)
- **Write**: once per conversation turn, at `save_memory_node` (graph END)

### Extraction mechanism
At the end of each turn, an LLM call with a structured extraction prompt
identifies any new preferences the user stated. This is more robust than
regex-based extraction because preferences can be expressed in many ways:
- "I'm vegetarian" → `{"diet": "vegetarian"}`
- "We're travelling with our toddler" → `{"travel_companions": "toddler"}`
- "I can't do early starts" → `{"dislikes": "early morning activities"}`

### Justification
A flat key-value dictionary is the correct structure because:
- Preferences are **sparse** — not every user has every preference
- Preferences are **heterogeneous** — the key space is open-ended and evolves
- Preferences are **individually updateable** — a new statement about diet
  should not require touching the budget key
- A relational schema would need schema migrations for every new preference type;
  a JSON key-value store handles open-ended keys naturally

JSON file (rather than a database table) is appropriate at this scale. For a
multi-user production system, the preference store would be a proper key-value
database (Redis, DynamoDB) or a PostgreSQL JSONB column.

---

## Memory Type 3: Episodic (Past Session Records)

### What it is
Brief records of what happened in past sessions — what topics were discussed,
what preferences were revealed, what was recommended.

### Storage
Same **JSON file** (`db/user_memory.json`), under `user_id → "episodes"`.
Rolling window of the last **20 episodes**.

### Schema
```json
{
  "alice": {
    "preferences": {...},
    "episodes": [
      {
        "timestamp": "2026-08-20T19:30:00",
        "summary":   "Discussed Goa beach options. New prefs: {\"diet\": \"vegetarian\", \"travel_companions\": \"partner and toddler\"}"
      },
      {
        "timestamp": "2026-08-21T10:15:00",
        "summary":   "Discussed Tokyo transport, sushi recommendations."
      }
    ]
  }
}
```

### Access pattern
- **Write**: appended at the end of every session turn (alongside preference saving)
- **Read**: not currently injected into the prompt (Week 2 implementation)
           — this is a Week 3 enhancement (semantic search over past episodes)

### Justification
A list of timestamped summaries is the simplest correct structure because:
- Episodes are **append-only** — new ones are added, old ones are never edited
- Access is by **recency** — the agent cares about recent history more than old
- The rolling window bounds storage at O(1) — no unbounded growth

For a production system, episodes would be stored in a vector database so the
agent can semantically search past sessions ("last time we discussed Goa…").
The current list approach is sufficient for Week 2 and lays the groundwork
for that enhancement.

---

## Design Trade-offs Summary

| Memory Type | Current storage | Production storage     | When to upgrade        |
|-------------|----------------|------------------------|------------------------|
| Short-term  | SQLite         | Same (SQLite scales)   | High concurrency       |
| Long-term   | JSON file      | Redis / DynamoDB       | Multi-user, multi-server |
| Episodic    | JSON list      | pgvector / Pinecone    | Semantic search needed |

The Week 2 choices prioritise **zero setup** and **clarity** over scalability.
Every component runs locally without infrastructure. The upgrade paths are clear.

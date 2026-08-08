# Week 1 — ReAct Agent (no frameworks)

A ~180-line ReAct-style agent built on the **raw Groq API** — no LangChain, no AutoGen.
Demonstrates the full Reason → Act → Observe loop with three real tools.

## File Structure

```
week1/
├── agent.py          # ReAct loop, Groq client, failure logger
├── tools.py          # Tool schemas (JSON) + implementations + dispatch table
├── prompts.py        # System prompt, few-shot examples, decomposition suffix
├── sample.txt        # Local file used by the read_file tool
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── failure_log.csv   # Auto-created; one row per failure encountered
```

## Setup

```powershell
pip install -r requirements.txt
```

Create a `.env` file in `week1/` (already included — do **not** commit it to git):

```
GROQ_API_KEY=your_key_here
```

Get a free key at <https://console.groq.com>.

## Run

```powershell
python agent.py
```

## Tools

| Tool | What it does | API / source |
|---|---|---|
| `calculator` | Evaluates math expressions safely (sandboxed `eval`) | Python `math` module |
| `get_weather` | Current temp & wind for any city | Open-Meteo (free, no key) |
| `read_file` | Reads a local text file (path-traversal-safe) | Local filesystem |

## How the loop works

```
User query
    │
    ▼
┌─────────────────────────────────────────────┐
│  1. Send messages + tool schemas to Groq    │
│  2. Model responds with tool_calls OR text  │
│  3a. No tool_calls → return final answer    │
│  3b. Tool call → parse JSON args            │
│       ├─ Bad JSON  → log + feed error back  │
│       ├─ Bad name  → log + feed error back  │
│       └─ Execute   → feed result back       │
│  4. Repeat (max 8 iterations)               │
└─────────────────────────────────────────────┘
```

## Adding a new tool

1. Add its implementation function to `tools.py`
2. Add its JSON schema to the `SCHEMAS` list in `tools.py`
3. Register it in the `DISPATCH` dict in `tools.py`

No changes needed in `agent.py`.

## Failure log

Every error (bad JSON, hallucinated tool name, wrong args, tool errors, max iterations)
is appended to `failure_log.csv` automatically with a timestamp, query, and error detail.
This CSV is the design rationale sheet referenced in the Week 1 write-up.

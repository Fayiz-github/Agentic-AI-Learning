"""
agent.py — ReAct-style agent (raw Groq API, no frameworks).

Architecture
------------
  prompts.py  → system prompt + few-shot examples
  tools.py    → JSON schemas + tool implementations + dispatch table
  agent.py    → Groq client + ReAct loop + logging + entry-point

Run
---
  pip install -r requirements.txt
  set GROQ_API_KEY=your_key_here   # Windows
  python agent.py
"""

import csv
import json
import os
import sys
from datetime import datetime
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from groq import Groq

load_dotenv()  # reads .env from the current directory

from prompts import SYSTEM, FEW_SHOT, DECOMPOSE_SUFFIX
from tools import SCHEMAS, DISPATCH

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL        = "llama-3.3-70b-versatile"
MAX_ITER     = 8          # hard cap — prevents infinite tool-call loops
TEMPERATURE  = 0.2        # low = more deterministic reasoning
MAX_TOKENS   = 1024       # per completion — keeps context growth predictable
LOG_FILE     = "failure_log.csv"

# ── Groq client ───────────────────────────────────────────────────────────────
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    sys.exit("ERROR: GROQ_API_KEY environment variable is not set.")
client = Groq(api_key=api_key)


# ── Failure logger ────────────────────────────────────────────────────────────
def log_failure(
    iteration: int,
    failure_type: str,
    tool_name: str,
    raw_args: str,
    error_msg: str,
    query: str,
) -> None:
    """Append one failure row to failure_log.csv (creates headers if new)."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp", "query", "iteration",
                "failure_type", "tool_name", "raw_args", "error_msg",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp":    datetime.now().isoformat(timespec="seconds"),
            "query":        query,
            "iteration":    iteration,
            "failure_type": failure_type,
            "tool_name":    tool_name,
            "raw_args":     raw_args,
            "error_msg":    error_msg,
        })


# ── ReAct loop ────────────────────────────────────────────────────────────────
def run_agent(query: str, decompose: bool = False) -> str:
    """
    Run the ReAct (Reason → Act → Observe) loop for a single user query.

    Parameters
    ----------
    query      : The user's natural-language question.
    decompose  : If True, append the decomposition suffix to encourage
                 explicit step-listing before tool calls.

    Returns
    -------
    The agent's final answer as a string.
    """
    user_content = query + DECOMPOSE_SUFFIX if decompose else query

    # Build initial message list: system → few-shot examples → user query
    messages: list[dict] = (
        [{"role": "system", "content": SYSTEM}]
        + FEW_SHOT
        + [{"role": "user", "content": user_content}]
    )

    for iteration in range(1, MAX_ITER + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=SCHEMAS,
            tool_choice="auto",
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        msg = response.choices[0].message

        # ── No tool call → model has enough info → return final answer ────────
        if not msg.tool_calls:
            return msg.content or "(no response)"

        # Keep the assistant turn (may contain multiple parallel calls)
        messages.append(msg)

        # ── Process every tool call in this turn ──────────────────────────────
        for tc in msg.tool_calls:
            fn_name  = tc.function.name
            raw_args = tc.function.arguments
            print(f"  [iter {iteration}] CALL  {fn_name}({raw_args})")

            # ── Parse arguments ───────────────────────────────────────────────
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                error = f"ERROR: Malformed JSON arguments — {exc}"
                log_failure(iteration, "malformed_json", fn_name, raw_args, str(exc), query)
                print(f"             ERR   {error}")
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": error}
                )
                continue

            # ── Dispatch ──────────────────────────────────────────────────────
            fn = DISPATCH.get(fn_name)
            if fn is None:
                error = f"ERROR: Unknown tool '{fn_name}'. Available: {list(DISPATCH)}"
                log_failure(iteration, "hallucinated_tool", fn_name, raw_args, error, query)
                print(f"             ERR   {error}")
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": error}
                )
                continue

            # ── Execute ───────────────────────────────────────────────────────
            try:
                result = fn(**args)
            except TypeError as exc:
                result = f"ERROR: Wrong arguments for '{fn_name}' — {exc}"
                log_failure(iteration, "wrong_args", fn_name, raw_args, str(exc), query)

            if str(result).startswith("ERROR:"):
                log_failure(iteration, "tool_error", fn_name, raw_args, result, query)

            print(f"             RES   {result}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
            )

    # ── Guard: max iterations exceeded ───────────────────────────────────────
    error = "ERROR: Max iterations reached without a final answer."
    log_failure(MAX_ITER, "max_iterations", "", "", error, query)
    return error


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        ("What is sqrt(144) + 2**8?",                          False),
        ("What is the current temperature in Tokyo?",          False),
        ("Read sample.txt and count how many lines it has.",   False),
        ("Compare the weather in Paris and Mumbai right now.", True),
    ]

    for query, decompose in test_queries:
        print(f"\n{'='*60}")
        print(f"USER: {query}")
        print(f"{'='*60}")
        answer = run_agent(query, decompose=decompose)
        print(f"\nAGENT: {answer}")

    print(f"\n[Failures (if any) logged to {LOG_FILE}]")

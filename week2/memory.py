"""
memory.py — Three layers of memory for the Week 2 agent.

  Short-term:  The messages list inside AgentState. Lives in RAM during a
               session and is automatically saved to SQLite by LangGraph's
               checkpointer so it survives process restarts.

  Long-term:   User preferences (diet, budget, travel style, etc.) saved to a
               JSON file keyed by user_id. Persists between sessions — read at
               the start of every conversation so the agent already knows the
               user's preferences.

  Episodic:    A rolling list of short session summaries appended to the same
               JSON file after every turn, so the agent can recall what topics
               were discussed in past sessions.

Run standalone to see all three memory types in action:
    python memory.py
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()   # Read OPENAI_API_KEY from .env into os.environ

# ─────────────────────────────────────────────────────────────────────────────
# Storage setup — locate where memory files will be saved
# ─────────────────────────────────────────────────────────────────────────────

# os.path.abspath(__file__) gives the full disk path to this memory.py file.
# os.path.dirname() strips the filename, leaving just the folder path.
this_folder = os.path.dirname(os.path.abspath(__file__))

# Build the path to the db/ subfolder (e.g. "C:/projects/.../week2/db")
DB_PATH = Path(this_folder) / "db"
DB_PATH.mkdir(exist_ok=True)   # Create the folder if it does not exist yet

# All users' preferences and episode history are stored in a single JSON file
MEMORY_FILE = DB_PATH / "user_memory.json"


# ─────────────────────────────────────────────────────────────────────────────
# Memory Type 1: Long-term memory — user preferences
#
# The JSON file on disk looks like this:
# {
#   "alice": {
#     "preferences": {"diet": "vegetarian", "travel_style": "budget"},
#     "episodes":    [...]
#   },
#   "bob": { ... }
# }
#
# A flat key→value dict is used for preferences because every user has
# different ones and individual keys can be updated without touching the rest.
# ─────────────────────────────────────────────────────────────────────────────

def _load_memory_store():
    """Read the JSON memory file from disk and return it as a Python dict.
    Returns an empty dict {} on the very first run when no file exists yet."""
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE, encoding="utf-8") as file:
            memory_store = json.load(file)   # json.load() parses the file into a Python dict
        return memory_store
    else:
        return {}   # first run — no file exists yet


def _save_memory_store(memory_store):
    """Write the in-memory dict back to the JSON file on disk.

    indent=2 makes the saved file human-readable.
    ensure_ascii=False stores non-English characters (Japanese, French accents, etc.)
    correctly instead of escaping them.
    """
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory_store, file, indent=2, ensure_ascii=False)


def load_preferences(user_id):
    """Return this user's saved preferences as a plain-text string.

    The string is formatted to be inserted directly into the agent's system prompt
    so the LLM knows the user's diet, budget, etc. before it starts answering.
    Returns an empty string if no preferences are saved yet.
    """
    memory_store = _load_memory_store()

    # Check if this user has any data saved
    if user_id not in memory_store:
        return ""

    if "preferences" not in memory_store[user_id]:
        return ""

    preferences = memory_store[user_id]["preferences"]
    if not preferences:
        return ""   # the dict exists but is empty

    # Format each preference as a bullet point
    lines = []
    for key, value in preferences.items():
        readable_key = key.replace("_", " ")   # convert "travel_style" → "travel style"
        lines.append("  - " + readable_key + ": " + value)

    preferences_text = "Remembered user preferences:\n" + "\n".join(lines)
    return preferences_text


def save_preference(user_id, key, value):
    """Save a single preference for this user.
    Overwrites the key if it already exists."""
    memory_store = _load_memory_store()

    # Create a fresh entry for this user if they are not in the store yet
    if user_id not in memory_store:
        memory_store[user_id] = {"preferences": {}, "episodes": []}

    # Set or overwrite the preference value
    memory_store[user_id]["preferences"][key] = value

    # Write back to disk immediately so nothing is lost if the process restarts
    _save_memory_store(memory_store)


# ─────────────────────────────────────────────────────────────────────────────
# Memory Type 2: Short-term memory — conversation history with summarisation
#
# The messages list IS the short-term memory. LangGraph's SQLite checkpointer
# saves it automatically between runs.
#
# Problem: very long conversations eventually exceed the LLM's context window
# (the maximum amount of text the model can process in one call).
#
# Solution: once the conversation exceeds MAX_MESSAGES non-system messages,
# summarise the OLDER half into a single compact SystemMessage and discard
# the originals. Keep the NEWER half verbatim so the model has full context
# for the current exchange.
# ─────────────────────────────────────────────────────────────────────────────

MAX_MESSAGES = 8   # summarisation kicks in once this many messages are exceeded


def summarize_if_long(messages, llm, max_messages=MAX_MESSAGES):
    """Summarise the older half of the conversation if it has grown too long.
    Returns the original list unchanged if it is still within the limit."""

    # Separate SystemMessages (agent instructions) from regular conversation messages.
    # SystemMessages must always be kept — they define the agent's role and rules.
    system_messages     = [m for m in messages if isinstance(m, SystemMessage)]
    non_system_messages = [m for m in messages if not isinstance(m, SystemMessage)]

    # Nothing to do if the conversation is still short enough
    if len(non_system_messages) <= max_messages:
        return messages

    # Keep the most recent half verbatim; summarise everything older than that.
    # Integer division: 8 // 2 = 4 → keep the 4 newest messages as-is.
    keep_count            = max_messages // 2
    messages_to_summarize = non_system_messages[:-keep_count]   # everything except the last N
    messages_to_keep      = non_system_messages[-keep_count:]   # the last N messages

    # Ask the LLM to write a 2–3 sentence summary of the older messages
    summary_prompt = [
        SystemMessage(content=(
            "You are a conversation summariser. "
            "Summarise the following conversation excerpt in 2-3 sentences. "
            "Preserve: key facts discussed, user preferences revealed, and "
            "any decisions or recommendations made. Be concise."
        ))
    ]
    # Add each older message so the LLM sees the full context to summarise
    for msg in messages_to_summarize:
        summary_prompt.append(msg)

    summary_prompt.append(HumanMessage(content="Please provide the summary now."))

    # Call the LLM to generate the summary text
    summary_response = llm.invoke(summary_prompt)
    summary_text     = summary_response.content   # a plain string

    # Wrap the summary in a SystemMessage so the LLM treats it as background context
    summary_message = SystemMessage(content="[Summary of earlier conversation]: " + summary_text)

    # Reassemble: system instructions + compact summary + the recent verbatim messages
    result = []
    for msg in system_messages:
        result.append(msg)
    result.append(summary_message)
    for msg in messages_to_keep:
        result.append(msg)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Memory Type 3: Episodic memory — records of past sessions
#
# After each turn, a short note describing what was discussed is appended.
# The list is capped at MAX_EPISODES entries (a rolling window) so it never
# grows forever. When the cap is hit, the oldest entry is dropped.
# ─────────────────────────────────────────────────────────────────────────────

MAX_EPISODES = 20   # maximum number of past sessions to remember per user


def save_episode(user_id, summary):
    """Append a brief record of this session to the user's episode history."""
    memory_store = _load_memory_store()

    # Create a fresh entry for this user if they do not exist in the store yet
    if user_id not in memory_store:
        memory_store[user_id] = {"preferences": {}, "episodes": []}

    # Build the episode record with a timestamp and the summary text.
    # isoformat(timespec="seconds") gives a compact timestamp like "2024-03-15T14:22:00"
    episode = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "summary":   summary,
    }
    memory_store[user_id]["episodes"].append(episode)

    # Enforce the rolling window — keep only the most recent MAX_EPISODES entries.
    # Slicing with [-MAX_EPISODES:] takes the last N items from the list.
    all_episodes = memory_store[user_id]["episodes"]
    memory_store[user_id]["episodes"] = all_episodes[-MAX_EPISODES:]

    _save_memory_store(memory_store)


def load_episodes(user_id):
    """Return the list of past session records for this user (oldest first)."""
    memory_store = _load_memory_store()

    if user_id not in memory_store:
        return []

    if "episodes" not in memory_store[user_id]:
        return []

    return memory_store[user_id]["episodes"]


# ─────────────────────────────────────────────────────────────────────────────
# Preference extraction — LLM-powered, runs at the end of each turn
#
# The full conversation is sent to the LLM, which identifies any personal
# preferences the user mentioned and returns them as a JSON object.
# Each preference is then saved individually.
# ─────────────────────────────────────────────────────────────────────────────

# System prompt used for preference extraction
_EXTRACTION_PROMPT = """\
You are a preference extractor. Read the conversation below and identify any
explicit personal preferences the user revealed about themselves.

Preferences to look for include (but are not limited to):
  - Dietary restrictions or preferences (vegetarian, vegan, halal, allergies)
  - Travel companions (solo, couple, family with children, group)
  - Budget level (backpacker, mid-range, luxury, specific daily budget)
  - Travel style (adventure, relaxation, culture, nightlife)
  - Dislikes (crowds, early mornings, long flights, spicy food)
  - Physical needs (wheelchair access, no stairs, etc.)
  - Languages spoken

Output ONLY a JSON object mapping snake_case_key -> "value string".
If no new preferences are mentioned, output: {}

Do NOT include preferences inferred from questions — only those the user
explicitly stated about themselves.
Output only valid JSON. No explanation, no markdown fences.
"""


def extract_and_save(messages, user_id, llm=None):
    """Use the LLM to extract user preferences from the conversation and save them.

    Also records a brief episodic memory entry of what was discussed this session.
    Returns the dict of newly extracted preferences (empty dict if none found).
    """
    # If no LLM was passed in, create one.
    # temperature=0 makes output maximally predictable — good for structured extraction.
    if llm is None:
        llm = ChatOpenAI(
            model="gpt-5-nano",
            temperature=0,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )

    # Filter out SystemMessages — only the actual human↔agent conversation is needed
    conversation = [msg for msg in messages if not isinstance(msg, SystemMessage)]

    # Nothing to extract from an empty conversation
    if not conversation:
        return {}

    # Build the extraction prompt: instructions + the conversation + a trigger message
    extraction_messages = [SystemMessage(content=_EXTRACTION_PROMPT)]
    for msg in conversation:
        extraction_messages.append(msg)
    extraction_messages.append(HumanMessage(content="Extract preferences now. Output only JSON."))

    # Call the LLM and parse the response
    try:
        response     = llm.invoke(extraction_messages)
        raw_response = response.content.strip()   # .strip() removes leading/trailing whitespace

        # The model sometimes wraps its JSON in markdown code fences (```json ... ```)
        # even though it was told not to. Strip those fences here as a safety measure.
        if raw_response.startswith("```"):
            # split("```") on "```json\n{...}\n```" gives ["", "json\n{...}\n", ""]
            parts        = raw_response.split("```")
            raw_response = parts[1]   # take the content between the first pair of fences

            # Remove the optional "json" language tag
            if raw_response.startswith("json"):
                raw_response = raw_response[4:]   # skip the 4-character "json" prefix

        new_preferences = json.loads(raw_response)   # parse the JSON string into a Python dict

        # Guard: make sure the LLM returned a dict and not something else
        if not isinstance(new_preferences, dict):
            new_preferences = {}

    except Exception:
        # If anything goes wrong (bad JSON, network error, etc.), use an empty dict
        new_preferences = {}

    # Save each extracted preference individually so existing ones are not overwritten
    for key, value in new_preferences.items():
        save_preference(user_id, key, str(value))   # str() ensures value is always a string

    # Build a brief episodic summary: collect the first 50 chars of each user message.
    # A set is used to avoid listing the same topic twice.
    seen_topics = set()
    topic_list  = []
    for msg in conversation:
        if isinstance(msg, HumanMessage) and msg.content:
            topic = msg.content[:50]
            if topic not in seen_topics:
                seen_topics.add(topic)
                topic_list.append(topic)

    # Include at most 3 topics in the episode summary to keep it concise
    topics_string   = ", ".join(topic_list[:3])
    episode_summary = "Discussed: " + topics_string

    # Also mention any newly saved preferences in the episode record
    if new_preferences:
        episode_summary += ". New prefs: " + json.dumps(new_preferences, ensure_ascii=False)

    save_episode(user_id, episode_summary)

    return new_preferences


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo — run "python memory.py" to see all three memory types
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    llm  = ChatOpenAI(
        model="gpt-5-nano",
        temperature=0,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )
    USER = "demo_traveller_99"   # fake user_id used only for this demo run

    print("\n" + "=" * 60)
    print("DAY 5 — Memory Design Demonstration")
    print("=" * 60)

    # Step 1: Manually save preferences (simulates a user filling in their profile)
    print("\n[1] Saving preferences manually...")
    save_preference(USER, "diet",              "vegetarian")
    save_preference(USER, "travel_style",      "budget backpacker")
    save_preference(USER, "travel_companions", "solo")
    print("    Saved: diet=vegetarian, travel_style=budget backpacker, travel_companions=solo")

    # Step 2: Load those preferences back (simulates opening a new session)
    print("\n[2] Loading preferences (simulates a new session starting)...")
    preferences_text = load_preferences(USER)
    print("    " + preferences_text)

    # Step 3: Demonstrate short-term summarisation with a fake long conversation
    print("\n[3] Short-term memory — summarisation demo...")

    fake_messages = []
    topics = ["Paris", "Tokyo", "Goa", "New York", "Mumbai", "Paris", "Tokyo"]

    # Build 14 fake messages (7 cities × 2 messages each)
    for topic in topics:
        fake_messages.append(
            HumanMessage(content="Tell me about vegetarian food options in " + topic + ".")
        )
        fake_messages.append(
            AIMessage(content="Here is some information about vegetarian food in " + topic + ": [details...]")
        )

    # Add 2 more to go above the max_messages=10 threshold
    fake_messages.append(HumanMessage(content="And what about Goa beaches?"))
    fake_messages.append(AIMessage(content="Goa has many beautiful beaches. [details...]"))

    print("    Before summarisation: " + str(len(fake_messages)) + " messages")

    # summarize_if_long() will summarise the older half (16 > max_messages=10)
    trimmed_messages = summarize_if_long(fake_messages, llm, max_messages=10)
    print("    After summarisation:  " + str(len(trimmed_messages)) + " messages")

    # Print the generated summary so the output can be inspected
    for msg in trimmed_messages:
        if isinstance(msg, SystemMessage) and "Summary of earlier" in msg.content:
            print("    Summary generated: " + msg.content[:120] + "...")

    # Step 4: Show preference extraction from a realistic fake conversation
    print("\n[4] Preference extraction from a simulated conversation...")

    test_conversation = [
        HumanMessage(content="I'm planning a trip to Goa next March with my partner."),
        AIMessage(content="March is perfect for Goa — peak season, warm and dry. What kind of trip are you looking for?"),
        HumanMessage(content=(
            "We're both vegetarian. We prefer quieter beaches over the party scene. "
            "Our daily budget is around 50 USD per person."
        )),
        AIMessage(content=(
            "South Goa is ideal for you — Palolem and Agonda are calm, beautiful, "
            "and well-stocked with vegetarian restaurants. On $50/day you can stay "
            "comfortably in a beach hut and eat well."
        )),
    ]

    print("    Simulated conversation:")
    for msg in test_conversation:
        role = "USER " if isinstance(msg, HumanMessage) else "AGENT"
        print("      [" + role + "] " + msg.content[:80] + "...")

    extracted_preferences = extract_and_save(test_conversation, USER, llm)
    print("\n    Extracted and saved:")
    print("    " + json.dumps(extracted_preferences, indent=4))

    # Step 5: Show the episodic memory records
    print("\n[5] Episodic memory — records of past sessions...")
    past_episodes = load_episodes(USER)
    print("    Episodes on record: " + str(len(past_episodes)))

    # Show only the 3 most recent episodes
    for episode in past_episodes[-3:]:
        print("    [" + episode["timestamp"] + "] " + episode["summary"][:90] + "...")

    # Step 6: Reload preferences to confirm they survive a process restart
    print("\n[6] Cross-session test — reload preferences in a simulated fresh session...")
    fresh_preferences = load_preferences(USER)
    print("    " + fresh_preferences)

    print("\n[Day 5 complete]")
    print("    Memory file: " + str(MEMORY_FILE))

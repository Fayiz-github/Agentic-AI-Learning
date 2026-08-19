"""
memory.py — Three types of memory for the Week 2 agent.

  Short-term:  The message list in AgentState — lives in memory each session,
               automatically saved to SQLite by LangGraph's checkpointer.
  Long-term:   User preferences saved to a JSON file, keyed by user_id.
               Survives process restarts. Read at session start, written when updated.
  Episodic:    A list of past session summaries in the same JSON file.
               Appended after every session so the agent can recall past conversations.

This module is also imported by agent.py.

Run standalone:
    python memory.py
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()   # reads GROQ_API_KEY from .env

# ---------------------------------------------------------------------------
# Storage setup — figure out where to save memory files
# ---------------------------------------------------------------------------

# os.path.abspath(__file__) gives the absolute path to this Python file itself.
# os.path.dirname() strips the filename, leaving just the folder path.
this_folder = os.path.dirname(os.path.abspath(__file__))

# Build the path to the db/ subfolder, e.g. "C:/projects/.../week2/db"
DB_PATH     = Path(this_folder) / "db"
DB_PATH.mkdir(exist_ok=True)   # create the folder if it doesn't exist yet

# The single JSON file that holds all user preferences and episode history
MEMORY_FILE = DB_PATH / "user_memory.json"


# ---------------------------------------------------------------------------
# Memory Type 1: Long-term memory — user preferences
#
# The JSON file looks like this:
# {
#   "alice": {
#     "preferences": {"diet": "vegetarian", "travel_style": "budget"},
#     "episodes": [...]
#   }
# }
#
# We use a flat key->value dict for preferences because they're sparse
# (each user has different ones) and can be updated individually.
# ---------------------------------------------------------------------------

def _load_memory_store():
    """Read the JSON memory file from disk and return it as a Python dict.
    Returns an empty dict if the file doesn't exist yet (first run)."""
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE, encoding="utf-8") as file:
            memory_store = json.load(file)   # json.load() parses the file into a dict
        return memory_store
    else:
        return {}   # return empty dict on first run


def _save_memory_store(memory_store):
    """Write the dict back to the JSON file on disk.
    indent=2 makes the file human-readable.
    ensure_ascii=False allows non-English characters to be saved correctly."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory_store, file, indent=2, ensure_ascii=False)


def load_preferences(user_id):
    """Return this user's saved preferences as a plain-text string,
    ready to be inserted into the agent's system prompt.
    Returns an empty string if no preferences are saved yet."""
    memory_store = _load_memory_store()

    # Check if this user exists in the memory store
    if user_id not in memory_store:
        return ""   # no preferences yet

    # Check if this user has any preferences saved
    if "preferences" not in memory_store[user_id]:
        return ""

    preferences = memory_store[user_id]["preferences"]

    if not preferences:
        return ""   # preferences dict is empty

    # Format each preference as a bullet point line
    lines = []
    for key, value in preferences.items():
        # Replace underscores with spaces: "travel_style" -> "travel style"
        readable_key = key.replace("_", " ")
        lines.append("  - " + readable_key + ": " + value)

    # Join all lines and add a heading
    preferences_text = "Remembered user preferences:\n" + "\n".join(lines)
    return preferences_text


def save_preference(user_id, key, value):
    """Save a single preference for this user. Overwrites the key if it already exists."""
    memory_store = _load_memory_store()

    # If this user doesn't have an entry yet, create a fresh one
    if user_id not in memory_store:
        memory_store[user_id] = {"preferences": {}, "episodes": []}

    # Set or overwrite the preference
    memory_store[user_id]["preferences"][key] = value

    # Write the updated dict back to disk immediately
    _save_memory_store(memory_store)


# ---------------------------------------------------------------------------
# Memory Type 2: Short-term memory — conversation history with summarisation
#
# The message list IS the short-term memory. LangGraph's SQLite checkpointer
# saves it automatically. The problem: very long conversations eventually
# exceed the LLM's context window (the max text it can process at once).
#
# Solution: once we exceed MAX_MESSAGES non-system messages, summarise the
# oldest half into a single summary and discard the originals. Keep the
# newest half verbatim so the model has full context for the current exchange.
# ---------------------------------------------------------------------------

MAX_MESSAGES = 12   # start summarising once the conversation exceeds this many messages


def summarize_if_long(messages, llm, max_messages=MAX_MESSAGES):
    """If the conversation is too long, summarise the older half and return the trimmed list.
    If it's still short enough, return the original list unchanged."""

    # Separate system messages (instructions) from normal conversation messages.
    # System messages must be kept as-is — they give the agent its role.
    system_messages     = []
    non_system_messages = []

    for msg in messages:
        if isinstance(msg, SystemMessage):
            system_messages.append(msg)
        else:
            non_system_messages.append(msg)

    # If the conversation is still short enough, do nothing
    if len(non_system_messages) <= max_messages:
        return messages   # return unchanged

    # Decide how many recent messages to keep verbatim (the newest half)
    keep_count = max_messages // 2   # integer division: 12 // 2 = 6

    # Split the list: older messages get summarised, newer ones kept verbatim
    messages_to_summarize = non_system_messages[:-keep_count]   # everything except the last 6
    messages_to_keep      = non_system_messages[-keep_count:]   # the last 6 messages

    # Ask the LLM to write a 2-3 sentence summary of the older messages
    summary_prompt = []
    summary_prompt.append(
        SystemMessage(
            content=(
                "You are a conversation summariser. "
                "Summarise the following conversation excerpt in 2-3 sentences. "
                "Preserve: key facts discussed, user preferences revealed, and "
                "any decisions or recommendations made. Be concise."
            )
        )
    )
    # Add each message from the older half individually
    for msg in messages_to_summarize:
        summary_prompt.append(msg)

    summary_prompt.append(HumanMessage(content="Please provide the summary now."))

    # Call the LLM to generate the summary
    summary_response = llm.invoke(summary_prompt)
    summary_text     = summary_response.content   # the summary is a plain string

    # Wrap the summary in a SystemMessage so the LLM treats it as background context
    summary_message = SystemMessage(
        content="[Summary of earlier conversation]: " + summary_text
    )

    # Reassemble: system instructions + the summary + the recent verbatim messages
    result = []
    for msg in system_messages:
        result.append(msg)
    result.append(summary_message)
    for msg in messages_to_keep:
        result.append(msg)

    return result


# ---------------------------------------------------------------------------
# Memory Type 3: Episodic memory — records of past sessions
#
# After each session, we append a short note about what was discussed.
# The list is capped at MAX_EPISODES entries (a "rolling window") so it
# never grows without bound. Oldest entries are dropped when the cap is hit.
# ---------------------------------------------------------------------------

MAX_EPISODES = 20   # how many past sessions to remember


def save_episode(user_id, summary):
    """Append a brief record of this session to the user's episode history."""
    memory_store = _load_memory_store()

    # Create an entry for this user if it doesn't exist yet
    if user_id not in memory_store:
        memory_store[user_id] = {"preferences": {}, "episodes": []}

    # Build the episode record with a timestamp and the summary text
    # isoformat(timespec="seconds") gives a compact timestamp like "2024-03-15T14:22:00"
    episode = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "summary":   summary,
    }
    memory_store[user_id]["episodes"].append(episode)

    # Keep only the most recent MAX_EPISODES entries.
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


# ---------------------------------------------------------------------------
# Preference extraction — LLM-powered, runs at the end of each session
#
# We send the full conversation to the LLM and ask it to find any personal
# preferences the user mentioned (diet, budget, travel style, etc.)
# and return them as a JSON object. We then save each preference individually.
# ---------------------------------------------------------------------------

# Instructions for the preference-extraction LLM call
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
    """Use the LLM to pull user preferences from the conversation and save them.

    Also records an episodic memory of what was discussed this session.
    Returns the dict of newly extracted preferences (empty dict if none found).
    """
    # If no LLM was passed in, create one (temperature=0 = most predictable for extraction)
    if llm is None:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=os.environ.get("GROQ_API_KEY"),
        )

    # Filter out system messages — we only want the actual conversation
    conversation = []
    for msg in messages:
        if not isinstance(msg, SystemMessage):
            conversation.append(msg)

    # Nothing to extract from an empty conversation
    if not conversation:
        return {}

    # Build the prompt: system instructions + the conversation + a trigger message
    extraction_messages = []
    extraction_messages.append(SystemMessage(content=_EXTRACTION_PROMPT))

    # Add each conversation message individually
    for msg in conversation:
        extraction_messages.append(msg)

    extraction_messages.append(HumanMessage(content="Extract preferences now. Output only JSON."))

    # Call the LLM
    try:
        response     = llm.invoke(extraction_messages)
        raw_response = response.content.strip()   # .strip() removes leading/trailing whitespace

        # Sometimes the model wraps its JSON in code fences like ```json ... ```
        # even though we told it not to. Strip those fences here as a safety measure.
        if raw_response.startswith("```"):
            # split("```") on "```json\n{...}\n```" gives ["", "json\n{...}\n", ""]
            parts        = raw_response.split("```")
            raw_response = parts[1]   # the content between the first pair of fences

            # Remove the "json" language tag if present
            if raw_response.startswith("json"):
                raw_response = raw_response[4:]   # skip the first 4 characters ("json")

        new_preferences = json.loads(raw_response)   # parse the JSON string into a Python dict

        # Make sure the LLM returned a dict (it might return something else if confused)
        if not isinstance(new_preferences, dict):
            new_preferences = {}

    except Exception:
        # If anything goes wrong (bad JSON, network error, etc.), use an empty dict
        new_preferences = {}

    # Save each preference individually so existing ones aren't overwritten
    for key, value in new_preferences.items():
        save_preference(user_id, key, str(value))   # str() ensures the value is always a string

    # Build a short episode summary describing what was discussed this session.
    # Collect the first 50 characters of each user message as the "topic".
    # We use a set to avoid duplicate topics.
    seen_topics = set()
    topic_list  = []
    for msg in conversation:
        if isinstance(msg, HumanMessage) and msg.content:
            topic = msg.content[:50]
            if topic not in seen_topics:
                seen_topics.add(topic)
                topic_list.append(topic)

    # Show at most 3 topics in the episode summary
    topics_string   = ", ".join(topic_list[:3])
    episode_summary = "Discussed: " + topics_string

    # Also mention any newly extracted preferences in the episode record
    if new_preferences:
        episode_summary = episode_summary + ". New prefs: " + json.dumps(new_preferences, ensure_ascii=False)

    save_episode(user_id, episode_summary)

    return new_preferences


# ---------------------------------------------------------------------------
# Standalone demo — run "python memory.py" to see all memory types in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    llm  = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ.get("GROQ_API_KEY"),
    )
    USER = "demo_traveller_99"   # a fake user ID just for this demo

    print("\n" + "=" * 60)
    print("DAY 5 — Memory Design Demonstration")
    print("=" * 60)

    # --- 1. Manually save some preferences (simulates a user filling in their profile) ---
    print("\n[1] Saving preferences manually...")
    save_preference(USER, "diet", "vegetarian")
    save_preference(USER, "travel_style", "budget backpacker")
    save_preference(USER, "travel_companions", "solo")
    print("    Saved: diet=vegetarian, travel_style=budget backpacker, travel_companions=solo")

    # --- 2. Load those preferences back (simulates opening a new session) ---
    print("\n[2] Loading preferences (simulates a new session starting)...")
    preferences_text = load_preferences(USER)
    print("    " + preferences_text)

    # --- 3. Show short-term summarisation by building a fake long conversation ---
    print("\n[3] Short-term memory — summarisation demo...")

    fake_messages = []
    topics = ["Paris", "Tokyo", "Goa", "New York", "Mumbai", "Paris", "Tokyo"]

    # Build a fake conversation: 7 cities x 2 messages each = 14 messages
    for topic in topics:
        fake_messages.append(
            HumanMessage(content="Tell me about vegetarian food options in " + topic + ".")
        )
        fake_messages.append(
            AIMessage(content="Here is some information about vegetarian food in " + topic + ": [details...]")
        )

    # Add 2 more messages to go above the max_messages=10 threshold
    fake_messages.append(HumanMessage(content="And what about Goa beaches?"))
    fake_messages.append(AIMessage(content="Goa has many beautiful beaches. [details...]"))

    print("    Before summarisation: " + str(len(fake_messages)) + " messages")

    # summarize_if_long() will summarise the older half (16 > max_messages=10)
    trimmed_messages = summarize_if_long(fake_messages, llm, max_messages=10)
    print("    After summarisation:  " + str(len(trimmed_messages)) + " messages")

    # Find and print the summary message that was generated
    for msg in trimmed_messages:
        if isinstance(msg, SystemMessage):
            if "Summary of earlier" in msg.content:
                print("    Summary generated: " + msg.content[:120] + "...")

    # --- 4. Show preference extraction from a realistic conversation ---
    print("\n[4] Preference extraction from a simulated conversation...")

    test_conversation = [
        HumanMessage(content="I'm planning a trip to Goa next March with my partner."),
        AIMessage(content="March is perfect for Goa — peak season, warm and dry. What kind of trip are you looking for?"),
        HumanMessage(
            content=(
                "We're both vegetarian. We prefer quieter beaches over the party scene. "
                "Our daily budget is around 50 USD per person."
            )
        ),
        AIMessage(
            content=(
                "South Goa is ideal for you — Palolem and Agonda are calm, beautiful, "
                "and well-stocked with vegetarian restaurants. On $50/day you can stay "
                "comfortably in a beach hut and eat well."
            )
        ),
    ]

    print("    Simulated conversation:")
    for msg in test_conversation:
        if isinstance(msg, HumanMessage):
            role = "USER "
        else:
            role = "AGENT"
        print("      [" + role + "] " + msg.content[:80] + "...")

    extracted_preferences = extract_and_save(test_conversation, USER, llm)
    print("\n    Extracted and saved:")
    print("    " + json.dumps(extracted_preferences, indent=4))

    # --- 5. Show the episodic memory records ---
    print("\n[5] Episodic memory — records of past sessions...")
    past_episodes = load_episodes(USER)
    print("    Episodes on record: " + str(len(past_episodes)))

    # Show only the last 3 episodes
    recent_episodes = past_episodes[-3:]
    for episode in recent_episodes:
        print("    [" + episode["timestamp"] + "] " + episode["summary"][:90] + "...")

    # --- 6. Final check: reload preferences to confirm they survive a restart ---
    print("\n[6] Cross-session test — reload preferences in a simulated fresh session...")
    fresh_preferences = load_preferences(USER)
    print("    " + fresh_preferences)

    print("\n[Day 5 complete]")
    print("    Memory file: " + str(MEMORY_FILE))

"""
TRAVEL PLANNING AGENT -- a single AI agent with tools (LangGraph + Gemini)
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  Imagine planning a trip. You need to research three separate
  things: flights, hotels, and activities, then combine everything
  into one itinerary. This script does that with just ONE AI agent --
  no team, no separate specialists. Instead, the agent is given three
  TOOLS (functions it's allowed to call whenever it decides it needs
  to), and it figures out on its own which ones to use, in what
  order, and when it has gathered enough information to write the
  final itinerary.

  This is called a "ReAct agent" (short for Reason + Act). The agent
  repeats a loop:

      1. REASON -- think about what to do next
      2. ACT    -- call a tool (or decide it's done)
      3. OBSERVE -- read the tool's result
      4. repeat until it decides it has everything it needs, then
         write the final answer

  A TOOL, in this context, is just a normal Python function that
  we've marked as "callable by the AI." The AI reads the function's
  name and docstring to understand what the tool does and when to use
  it -- it doesn't see the code inside the function, only its
  description.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add langgraph langchain-google-genai python-dotenv
    2. Get a free Gemini API key from Google AI Studio, then put it in
       a file named ".env" in this same folder (create the file if it
       doesn't exist yet), with this one line inside it:
         GEMINI_API_KEY=your-key-here
    3. Run the script:
         uv run travel_single_agent_tools.py
"""

# time.perf_counter() is a precise stopwatch we use to measure how
# long the agent takes to plan the whole trip.
import time

# load_dotenv() (below) reads the ".env" file in this folder and
# copies whatever is in it into the environment variables for this
# run -- so GEMINI_API_KEY ends up available to the script without
# you having to set it by hand every time you open a new terminal.
from dotenv import load_dotenv

# `tool` is a decorator (a wrapper you place above a function using
# `@tool`) that turns a normal Python function into something an AI
# agent is allowed to call.
from langchain_core.tools import tool

# This is the Gemini chat model wrapper from LangChain. We use it to
# actually send text to Google's Gemini AI and get a text reply back.
from langchain_google_genai import ChatGoogleGenerativeAI

# `create_react_agent` is a ready-made "single agent with tools" loop
# from LangGraph. It builds the whole reason -> call a tool -> read
# the result -> repeat cycle for us automatically, so we don't have
# to write that loop ourselves.
from langgraph.prebuilt import create_react_agent

# Load the ".env" file now, before we create the Gemini model below --
# the model needs GEMINI_API_KEY to already be set by the time it's
# created, so this has to run first.
load_dotenv()


# --------------------------------------------------------------------
# A running log of token usage, so we can add up the true cost of the
# whole run at the end. This matters because there are TWO different
# kinds of Gemini calls happening in this script:
#   1. The agent's OWN reasoning calls (deciding what to do, and
#      writing the final itinerary) -- these show up automatically
#      inside result["messages"] once the agent finishes.
#   2. Each TOOL's own separate Gemini call (the specialist research)
#      -- these happen "inside" a tool function and are NOT part of
#      result["messages"], so we have to record them ourselves, right
#      where they happen.
# Without tracking both kinds, we'd undercount the real cost.
token_usage_log = []


def record_usage(answer) -> None:
    """Save one Gemini reply's token counts into token_usage_log, if
    the reply included that information."""
    usage = getattr(answer, "usage_metadata", None)
    if usage:
        token_usage_log.append(usage)


# --------------------------------------------------------------------
# STEP 1: Create ONE Gemini model. Both the agent's own thinking and
# every tool call below will use this same model.
# --------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")


# --------------------------------------------------------------------
# STEP 2: Describe the trip we're planning.
# --------------------------------------------------------------------
# Kept simple as a dictionary here so the example is easy to follow.
# In a real app, these three values would come from user input
# instead of being fixed like this.
TRIP = {
    "destination": "Kyoto, Japan",
    "dates": "5 days in November",
    "interests": "temples, local food, quiet walking spots",
}


# --------------------------------------------------------------------
# A small helper: safely get plain text out of a Gemini reply.
# --------------------------------------------------------------------
# Usually a Gemini reply's `.content` is just a plain string. But
# depending on the model and how it responds, Gemini sometimes
# returns `.content` as a LIST of pieces instead (e.g. separate text
# blocks) -- and treating a list like a string elsewhere in the code
# would crash. This helper checks which shape we got and always
# returns one clean string either way.
def get_text(answer) -> str:
    if isinstance(answer.content, str):
        # Already a plain string -- nothing to do.
        return answer.content

    # It's a list -- each item is usually either a plain string, or a
    # dictionary with a "text" field. We pull the text out of each
    # item and join them all into one string.
    pieces = []
    for item in answer.content:
        if isinstance(item, str):
            pieces.append(item)
        elif isinstance(item, dict) and "text" in item:
            pieces.append(item["text"])
    return "".join(pieces)


# --------------------------------------------------------------------
# STEP 3: Define the tools -- the abilities we're giving the agent.
# --------------------------------------------------------------------
# The `@tool` line just above each function is what registers it as
# something the agent is allowed to call. The docstring (the text in
# triple quotes right under the function's `def` line) is genuinely
# important -- the agent reads it to decide WHEN this tool is the
# right one to use, so it needs to clearly describe the tool's job.
#
# Inside each tool, we make our own separate call to Gemini with a
# narrow, focused prompt -- so each tool acts like a mini-specialist
# the main agent can call on for one specific kind of research.
@tool
def search_flights(destination: str, dates: str) -> str:
    """Look up realistic flight options (airline, rough price, flight
    time) for a trip to the given destination on the given dates."""
    answer = llm.invoke(
        f"You are a flights specialist. Suggest realistic flight options "
        f"(airlines, rough price range, flight time) for a trip to "
        f"{destination} during {dates}."
    )
    record_usage(answer)
    return get_text(answer)


@tool
def search_hotels(destination: str, dates: str) -> str:
    """Look up 2-3 hotel options at different price points for a trip
    to the given destination on the given dates."""
    answer = llm.invoke(
        f"You are a hotels specialist. Suggest 2-3 hotel options at "
        f"different price points for a trip to {destination} during {dates}."
    )
    record_usage(answer)
    return get_text(answer)


@tool
def search_activities(destination: str, interests: str) -> str:
    """Look up activities and sights in the given destination that
    match the traveller's stated interests."""
    answer = llm.invoke(
        f"You are a local activities specialist. Suggest activities and "
        f"sights in {destination} that match these interests: {interests}."
    )
    record_usage(answer)
    return get_text(answer)


# --------------------------------------------------------------------
# STEP 4: Build the agent.
# --------------------------------------------------------------------
# We give create_react_agent three things:
#   model  -- which AI model does the agent's thinking
#   tools  -- the list of tools it's allowed to call
#   prompt -- general instructions describing its job, shown to the
#             agent before every request
agent = create_react_agent(
    model=llm,
    tools=[search_flights, search_hotels, search_activities],
    prompt=(
        "You are a trip planner. When asked to plan a trip, use your "
        "tools to research flights, hotels, and activities, then write "
        "one clear day-by-day itinerary combining everything you found. "
        "Call all three tools before writing the itinerary."
    ),
)


# --------------------------------------------------------------------
# STEP 5: Ask the agent to plan our trip, and show the results.
# --------------------------------------------------------------------
# This block only runs when you execute this file directly
# (`uv run travel_single_agent_tools.py`), not when this file is
# imported by some other script.
if __name__ == "__main__":
    # Turn our TRIP details into one plain-English request, the same
    # way a person would type it to a chatbot.
    request = (
        f"Plan a trip to {TRIP['destination']} for {TRIP['dates']}. "
        f"My interests are: {TRIP['interests']}."
    )

    # Start a stopwatch before we run anything.
    start = time.perf_counter()

    # agent.invoke(...) runs the whole reason -> act -> observe loop,
    # as many times as the agent decides it needs to, and gives us
    # back the full conversation once it's finished.
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})

    # Stop the stopwatch and calculate how long it took.
    elapsed = time.perf_counter() - start

    # result["messages"] contains every step the agent took along the
    # way: its own reasoning, each tool call it made, each tool's
    # result, and finally its answer. The LAST message in that list
    # is the agent's final itinerary.
    final_message = result["messages"][-1]

    # Record token usage from the agent's own reasoning calls (its
    # first decision to call tools, and its final itinerary-writing
    # call). Only AI-authored messages carry usage information -- the
    # human request and the tool results don't.
    for message in result["messages"]:
        record_usage(message)

    print("=== ITINERARY ===")
    print(get_text(final_message))

    print("\n=== TIMING ===")
    print(f"Total time: {elapsed:.2f}s")

    # Count how many tool calls the agent actually made. This is
    # worth checking -- nothing forces the agent to use every tool,
    # so this tells us whether it called all three (flights, hotels,
    # activities) as intended, skipped one, or called one more than
    # once.
    messages_with_tool_calls = [m for m in result["messages"] if getattr(m, "tool_calls", None)]
    total_tool_calls = sum(len(m.tool_calls) for m in messages_with_tool_calls)
    print(f"Tool calls made: {total_tool_calls}")
    print(f"Total messages in the reasoning trace: {len(result['messages'])}")

    # Add up every recorded Gemini call -- both the agent's own
    # reasoning calls AND each tool's internal research call -- into
    # one true total for the whole run.
    total_input_tokens = sum(u["input_tokens"] for u in token_usage_log)
    total_output_tokens = sum(u["output_tokens"] for u in token_usage_log)
    total_tokens = sum(u["total_tokens"] for u in token_usage_log)

    print("\n=== TOKEN USAGE ===")
    print(f"Gemini calls made (agent reasoning + tool research combined): {len(token_usage_log)}")
    print(f"input_tokens={total_input_tokens} output_tokens={total_output_tokens} total_tokens={total_tokens}")
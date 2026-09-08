"""
TRAVEL PARALLEL FAN-OUT + SYNTHESISER EXAMPLE (LangGraph + Gemini)
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  You tell it a destination, some dates, and your interests -- for
  ANY trip, anywhere. It then needs to research three separate
  things: flights, hotels, and activities. Each of those is a
  separate AI call. There are two ways to do this:

      SEQUENTIAL: ask about flights, WAIT for the answer, then ask
      about hotels, WAIT for the answer, then ask about activities,
      WAIT for the answer. Total time = flights + hotels + activities.

      PARALLEL (a.k.a. "fan-out"): ask about all three AT THE SAME
      TIME, and wait only once, for whichever one takes longest.
      Total time = roughly the slowest single one of the three.

  This script builds BOTH versions using the exact same three
  "specialist" functions, so you can see the difference is purely
  about how they're wired together, not what they do.

  After all three specialists finish (whichever way we ran them), one
  more step -- the SYNTHESISER -- combines their three separate
  answers into one final, readable trip itinerary.

  Finally, the script times both versions with a real stopwatch and
  prints how much faster the parallel version was.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add langgraph langchain-google-genai python-dotenv
    2. Get a free Gemini API key from Google AI Studio, then put it in
       a file named ".env" in this same folder (create the file if it
       doesn't exist yet), with this one line inside it:
         GEMINI_API_KEY=your-key-here
    3. Run the script and type your trip details when asked
       (or just press Enter at each prompt to use the example trip):
         uv run travel_parallel_fanout.py
"""

# asyncio lets Python run several "wait for a reply" tasks (like our
# three Gemini calls) at the same time, instead of one at a time.
# Without asyncio, "parallel" wouldn't actually be parallel.
import asyncio

# We'll explain exactly what this is used for further down, at the
# State class -- short version: it lets three specialists safely add
# to the same list at the same time without overwriting each other.
import operator

# time.perf_counter() is a precise stopwatch we use to measure how
# long each version of the graph takes to run.
import time

from typing import Annotated, TypedDict

# load_dotenv() (below) reads the ".env" file in this folder and
# copies whatever is in it into the environment variables for this
# run -- so GEMINI_API_KEY ends up available to the script exactly as
# if you'd typed `$env:GEMINI_API_KEY = "..."` yourself, without
# having to do that by hand every time.
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END


# Load the ".env" file now, before we create the Gemini model below --
# ChatGoogleGenerativeAI needs GEMINI_API_KEY to already be set by the
# time it's created, so this has to run first.
load_dotenv()


# --------------------------------------------------------------------
# STEP 1: Create ONE Gemini model that every specialist will share.
# --------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")


# --------------------------------------------------------------------
# A small helper: safely get plain text out of a Gemini reply.
# --------------------------------------------------------------------
# Usually `answer.content` is just a string. But depending on the
# model and how it responds, Gemini sometimes returns `.content` as a
# LIST of pieces instead (e.g. separate text blocks) -- and joining a
# list into an f-string like that gives ugly, broken-looking output
# (or crashes, if you try to call string methods on it directly).
# This helper checks which shape we got and always returns one clean
# string either way, so the rest of the code doesn't have to worry
# about it.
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
# STEP 2: Describe the data that flows through the graph.
# --------------------------------------------------------------------
# destination / dates / interests -- filled in by us before the graph
#   starts, based on whatever trip the user asks about. Because these
#   live in the state (not hardcoded as constants), the exact same
#   graph can plan a trip to Kyoto, Lisbon, Cape Town, or anywhere
#   else -- just by changing what we put in these three fields.
#
# findings -- this is where each specialist writes its research.
#
# Annotated[list[str], operator.add] is the important, slightly
# advanced part here. Normally, if TWO nodes both tried to update the
# same field of the state at once, the second one would just
# overwrite the first one's answer, and we'd lose data. But since all
# three specialists run AT THE SAME TIME in the parallel version, we
# NEED a safe way for all three of their answers to be kept.
#
# "operator.add" tells LangGraph: "when more than one node updates
# `findings` at the same time, don't overwrite -- instead, ADD the
# lists together (i.e. combine them into one longer list)." That's
# exactly Python's behaviour for `[1, 2] + [3] == [1, 2, 3]`.
class State(TypedDict):
    destination: str
    dates: str
    interests: str
    findings: Annotated[list[str], operator.add]
    itinerary: str


def trip_prompt(state: State) -> str:
    """A small helper that turns the trip details in `state` into one
    block of text we can drop into any prompt we send to Gemini."""
    return (
        f"Destination: {state['destination']}\n"
        f"Dates: {state['dates']}\n"
        f"Interests: {state['interests']}"
    )


# --------------------------------------------------------------------
# STEP 3: The three specialists.
# --------------------------------------------------------------------
# Each one is an "async def" function (instead of a normal "def").
# That's what allows LangGraph to actually run more than one of these
# at the same time, rather than making the second one wait for the
# first to fully finish before it even starts.
#
# "await llm.ainvoke(...)" means: "send this to Gemini, and while
# we're waiting for the reply, let other tasks (like the other two
# specialists) run too, instead of just sitting idle."
#
# Notice none of these three functions mention any specific place --
# they just read whatever destination/dates/interests are currently
# in `state`, so the same code works for any trip.

# Specialist 1: researches flight options.
async def flights_agent(state: State) -> State:
    answer = await llm.ainvoke(
        f"You are a flights specialist. Suggest realistic flight options "
        f"(airlines, rough price range, flight time) for this trip:\n{trip_prompt(state)}"
    )
    # We return a ONE-ITEM list here, e.g. ["FLIGHTS:\n..."], because
    # the operator.add reducer explained above will combine this
    # one-item list with the other specialists' one-item lists into
    # one three-item list.
    return {"findings": [f"FLIGHTS:\n{get_text(answer)}"]}


# Specialist 2: researches hotel options.
async def hotels_agent(state: State) -> State:
    answer = await llm.ainvoke(
        f"You are a hotels specialist. Suggest 2-3 hotel options at different "
        f"price points for this trip:\n{trip_prompt(state)}"
    )
    return {"findings": [f"HOTELS:\n{get_text(answer)}"]}


# Specialist 3: researches activities and sights.
async def activities_agent(state: State) -> State:
    answer = await llm.ainvoke(
        f"You are a local activities specialist. Suggest activities and "
        f"sights matching the traveller's interests:\n{trip_prompt(state)}"
    )
    return {"findings": [f"ACTIVITIES:\n{get_text(answer)}"]}


# --------------------------------------------------------------------
# STEP 4: The synthesiser -- combines all three specialists' answers.
# --------------------------------------------------------------------
# This node only runs after ALL THREE specialists it depends on have
# finished (LangGraph handles that waiting for us automatically, based
# on how we connect the edges in STEP 5 below). By the time this runs,
# state["findings"] already contains all three specialists' text.
async def trip_planner(state: State) -> State:
    # Join the three separate findings into one big block of text,
    # with a blank line between each, so Gemini can read them clearly.
    combined = "\n\n".join(state["findings"])

    answer = await llm.ainvoke(
        f"You are a trip planner. Using the research below, write a clear "
        f"day-by-day itinerary for {state['dates']} in {state['destination']}.\n\n"
        f"{combined}"
    )
    return {"itinerary": get_text(answer)}


# --------------------------------------------------------------------
# STEP 5: Build the graph -- twice, from the SAME node functions.
# --------------------------------------------------------------------
# We wrap this in a function because we need to build the graph twice:
# once wired for "parallel" and once wired for "sequential". The node
# functions themselves (flights_agent, hotels_agent, etc.) never
# change -- only how we connect them with edges changes.
def build_graph(parallel: bool):
    graph = StateGraph(State)

    # Register all four functions as nodes, same as before.
    graph.add_node("flights_agent", flights_agent)
    graph.add_node("hotels_agent", hotels_agent)
    graph.add_node("activities_agent", activities_agent)
    graph.add_node("trip_planner", trip_planner)

    if parallel:
        # PARALLEL WIRING:
        # All three specialists connect directly to START. In
        # LangGraph, several edges leading out of the same node like
        # this means all of those next nodes are started together, in
        # the same step -- this is the actual "fan-out."
        graph.add_edge(START, "flights_agent")
        graph.add_edge(START, "hotels_agent")
        graph.add_edge(START, "activities_agent")

        # All three specialists connect to trip_planner. Because
        # trip_planner has THREE incoming edges, LangGraph will wait
        # for all three of them to finish before running trip_planner
        # -- and it will only run trip_planner ONCE, not three times.
        graph.add_edge("flights_agent", "trip_planner")
        graph.add_edge("hotels_agent", "trip_planner")
        graph.add_edge("activities_agent", "trip_planner")
    else:
        # SEQUENTIAL WIRING:
        # Each specialist points to the NEXT specialist, forming a
        # single chain. This forces LangGraph to run them one at a
        # time, in order, each one waiting for the previous to finish.
        graph.add_edge(START, "flights_agent")
        graph.add_edge("flights_agent", "hotels_agent")
        graph.add_edge("hotels_agent", "activities_agent")

        # Only the LAST specialist in the chain connects to
        # trip_planner. We don't need edges from flights_agent or
        # hotels_agent here too -- by the time activities_agent
        # finishes, all three specialists' results are already sitting
        # in state["findings"], thanks to the operator.add reducer.
        graph.add_edge("activities_agent", "trip_planner")

    # Same ending for both versions.
    graph.add_edge("trip_planner", END)

    return graph.compile()


# --------------------------------------------------------------------
# STEP 6: Ask the user which trip to plan.
# --------------------------------------------------------------------
# This is what makes the script work for ANY trip instead of one
# hardcoded destination. If the user just presses Enter without
# typing anything, we fall back to a sample trip so the script still
# runs immediately for a quick test.
def get_trip_from_user() -> dict:
    print("Plan a trip -- press Enter at any prompt to use the example trip.\n")

    destination = input("Destination (e.g. Lisbon, Portugal): ").strip()
    dates = input("Dates (e.g. 5 days in November): ").strip()
    interests = input("Interests (e.g. food, museums, hiking): ").strip()

    return {
        "destination": destination or "Kyoto, Japan",
        "dates": dates or "5 days in November",
        "interests": interests or "temples, local food, quiet walking spots",
    }


# --------------------------------------------------------------------
# STEP 7: Run both versions and time them with a stopwatch.
# --------------------------------------------------------------------
async def main():
    trip = get_trip_from_user()
    # Both graphs start with an empty "findings" list and "itinerary"
    # -- those two fields only get filled in as the graph runs.
    starting_state = {**trip, "findings": [], "itinerary": ""}

    # Build one graph wired for parallel, one wired for sequential.
    parallel_app = build_graph(parallel=True)
    sequential_app = build_graph(parallel=False)

    print(f"\nPlanning a trip to {trip['destination']}...\n")

    # --- Time the PARALLEL version ---
    start = time.perf_counter()                       # start the stopwatch
    parallel_result = await parallel_app.ainvoke(starting_state)
    parallel_time = time.perf_counter() - start        # read the stopwatch

    # --- Time the SEQUENTIAL version ---
    start = time.perf_counter()
    await sequential_app.ainvoke(starting_state)
    sequential_time = time.perf_counter() - start

    # --- Show the itinerary (from the parallel run) ---
    print("=== ITINERARY ===")
    print(parallel_result["itinerary"])

    # --- Report the timing results ---
    print("\n=== TIMING ===")
    print(f"Parallel:   {parallel_time:.2f}s")
    print(f"Sequential: {sequential_time:.2f}s")
    print(f"Speed-up:   {sequential_time / parallel_time:.2f}x")


# This only runs when the script is executed directly, e.g.
# `python3 travel_parallel_fanout.py`.
if __name__ == "__main__":
    # asyncio.run(...) is what actually starts our async main()
    # function and keeps it running until it's done.
    asyncio.run(main())
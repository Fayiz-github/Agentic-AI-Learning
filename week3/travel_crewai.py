"""
TRAVEL PLANNING AGENT -- built with CrewAI + Gemini
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  Imagine planning a trip. You need to research three separate
  things: flights, hotels, and activities. Instead of asking one AI
  to do all of this in one big, messy prompt, this script creates a
  small TEAM of AI agents, each with its own focus:

      - a FLIGHTS agent, good at flight questions
      - a HOTELS agent, good at hotel questions
      - an ACTIVITIES agent, good at recommending things to do
      - a TRIP PLANNER agent, whose job is to take everything the
        other three found and combine it into one clear itinerary

  CrewAI is the library used to build this team. In CrewAI's
  vocabulary:

      AGENT -- one "team member." Has a role (job title), a goal
               (what it's trying to achieve), and a backstory
               (context that shapes how it behaves and what tone it
               uses).

      TASK  -- one specific job assigned to one agent. Has a
               description (what to do) and an expected_output
               (what a good result looks like).

      CREW  -- the whole team: a list of agents + a list of tasks,
               wired together so it can actually run from start to
               finish.

  The three research tasks (flights, hotels, activities) don't depend
  on each other at all, so this script runs them AT THE SAME TIME
  instead of one after another -- that's faster than waiting for each
  one to finish before starting the next. Once all three are done,
  the trip planner agent combines their findings into one itinerary.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add crewai python-dotenv
    2. Get a free Gemini API key from Google AI Studio, then put it in
       a file named ".env" in this same folder (create the file if it
       doesn't exist yet), with this one line inside it:
         GEMINI_API_KEY=your-key-here
    3. Run the script:
         uv run travel_crewai.py
"""

# time.perf_counter() is a precise stopwatch we use to measure how
# long the whole crew takes to finish its work.
import time

# load_dotenv() (below) reads the ".env" file in this folder and
# copies whatever is in it into the environment variables for this
# run -- so GEMINI_API_KEY ends up available to the script without
# you having to set it by hand every time you open a new terminal.
from dotenv import load_dotenv

# These are the core CrewAI building blocks:
#   Agent    -- one AI "team member" with a role, goal, and backstory
#   Task     -- one job assigned to one agent
#   Crew     -- the whole team of agents + their tasks, ready to run
#   Process  -- controls the order tasks are considered in
#   LLM      -- CrewAI's wrapper for connecting to an AI model (in
#               our case, Google's Gemini)
from crewai import Agent, Task, Crew, Process, LLM

# os.environ lets us read environment variables (like our API key)
# directly in Python, so we can hand the key to the LLM ourselves
# instead of hoping it gets picked up automatically.
import os

# Load the ".env" file now, before we create the Gemini model below --
# the LLM needs GEMINI_API_KEY to already be set by the time it's
# created, so this has to run first.
load_dotenv()


# --------------------------------------------------------------------
# STEP 1: Create ONE Gemini model that every agent will share.
# --------------------------------------------------------------------
# CrewAI's LLM class can talk to many different AI providers through
# one common interface. The "gemini/" prefix at the start of the
# model name tells it to use Google's Gemini specifically.
#
# We pass `api_key=` explicitly here, reading it from the environment
# ourselves with os.environ.get(...), rather than leaving CrewAI to
# find it on its own. In practice, letting CrewAI look it up
# automatically doesn't always work reliably -- pulling it out
# ourselves and handing it over directly avoids that.
gemini_api_key = os.environ.get("GOOGLE_API_KEY")

if not gemini_api_key:
    # Fail loudly and immediately with a clear message, rather than
    # letting the script run and crash with a confusing error deep
    # inside CrewAI later on.
    raise SystemExit(
        "GEMINI_API_KEY was not found. Make sure you have a '.env' file "
        "in this folder containing the line: GEMINI_API_KEY=your-key-here"
    )

llm = LLM(model="gemini/gemini-3.5-flash", api_key=gemini_api_key)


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
# STEP 3: Define the agents -- WHO is on the team.
# --------------------------------------------------------------------
# Each Agent is built from three pieces of text, plus the model it
# should use to "think":
#
#   role      -- its job title, in a few words
#   goal      -- what it's trying to achieve
#   backstory -- background that shapes HOW it behaves
#
# These aren't just labels for us to read -- CrewAI actually weaves
# all three into the real prompt it sends to Gemini behind the
# scenes. A well-written backstory noticeably changes the tone and
# focus of what the agent produces, so it's worth writing a real one
# rather than leaving it blank.
flights_specialist = Agent(
    role="Flights Specialist",
    goal="Find realistic, well-matched flight options for the traveller",
    backstory="A travel agent who has booked thousands of international flights "
               "and knows how to balance price, convenience, and airline quality.",
    llm=llm,
)

hotels_specialist = Agent(
    role="Hotels Specialist",
    goal="Find hotel options across a range of price points",
    backstory="A hotel-industry veteran who knows how to match accommodation "
               "to a traveller's budget and priorities.",
    llm=llm,
)

activities_specialist = Agent(
    role="Local Activities Specialist",
    goal="Recommend activities and sights that match the traveller's interests",
    backstory="A local guide with deep knowledge of hidden gems as well as "
               "must-see spots, tailored to what each traveller actually enjoys.",
    llm=llm,
)

trip_planner = Agent(
    role="Trip Planner",
    goal="Combine research from the other specialists into one clear itinerary",
    backstory="An experienced trip planner who turns scattered research into a "
               "clean, day-by-day plan a traveller can actually follow.",
    llm=llm,
)


# --------------------------------------------------------------------
# STEP 4: Define the tasks -- WHAT each agent needs to do.
# --------------------------------------------------------------------
# Every Task links one job description to one agent responsible for
# doing it. `expected_output` matters more than it might look --
# CrewAI includes it in the prompt too, so it tells the agent exactly
# what "done" looks like and helps keep its answer focused.
#
# `async_execution=True` means: "don't make the next task in the list
# wait for this one to finish -- let it start running in the
# background instead." All three research tasks below have this flag,
# and none of them need each other's results, so CrewAI runs all
# three of them AT THE SAME TIME rather than one after another.
flights_task = Task(
    description=(
        f"Suggest realistic flight options (airlines, rough price range, "
        f"flight time) for a trip to {TRIP['destination']} during "
        f"{TRIP['dates']}."
    ),
    expected_output="2-3 flight options with airline, rough price, and flight time.",
    agent=flights_specialist,
    async_execution=True,
)

hotels_task = Task(
    description=(
        f"Suggest 2-3 hotel options at different price points for a trip to "
        f"{TRIP['destination']} during {TRIP['dates']}."
    ),
    expected_output="2-3 hotel options across different price points.",
    agent=hotels_specialist,
    async_execution=True,
)

activities_task = Task(
    description=(
        f"Suggest activities and sights in {TRIP['destination']} that match "
        f"these interests: {TRIP['interests']}."
    ),
    expected_output="A list of recommended activities and sights.",
    agent=activities_specialist,
    async_execution=True,
)

# `context=[...]` is how we hand one task's output to another task, so
# it can use that information in its own work. Here, the planning
# task's context is all three research tasks above -- so by the time
# this task runs, it will have all three specialists' findings
# available to read.
#
# Because this task depends on three tasks that are each running in
# the background, CrewAI automatically waits for ALL THREE of them to
# finish before starting this one. It also only runs this task ONCE,
# not three separate times.
planning_task = Task(
    description=(
        f"Using the flights, hotels, and activities research, write a clear "
        f"day-by-day itinerary for {TRIP['dates']} in {TRIP['destination']}."
    ),
    expected_output="A complete day-by-day itinerary.",
    agent=trip_planner,
    context=[flights_task, hotels_task, activities_task],
)


# --------------------------------------------------------------------
# STEP 5: Assemble the crew.
# --------------------------------------------------------------------
# A Crew just needs to know its full list of agents and its full list
# of tasks. `process=Process.sequential` means "consider the tasks in
# the order listed here" -- but that does NOT mean everything runs
# one at a time: the `async_execution=True` flags we set above still
# make the three research tasks run concurrently within that order.
crew = Crew(
    agents=[flights_specialist, hotels_specialist, activities_specialist, trip_planner],
    tasks=[flights_task, hotels_task, activities_task, planning_task],
    process=Process.sequential,
    verbose=False,
)


# --------------------------------------------------------------------
# STEP 6: Run the crew and show the results.
# --------------------------------------------------------------------
# This block only runs when you execute this file directly
# (`uv run travel_crewai.py`), not when this file is imported by some
# other script.
if __name__ == "__main__":
    # Start a stopwatch before we run anything.
    start = time.perf_counter()

    # crew.kickoff() is the one call that runs the ENTIRE crew --
    # every agent, every task, in the right order, waiting wherever
    # it needs to -- and gives us back the final result once
    # everything is done.
    result = crew.kickoff()

    # Stop the stopwatch and calculate how long it took.
    elapsed = time.perf_counter() - start

    # result.raw is the final itinerary text -- the output of the
    # very last task (the trip planner's task) in our list.
    print("=== ITINERARY ===")
    print(result.raw)

    print("\n=== TIMING ===")
    print(f"Total time: {elapsed:.2f}s")

    # CrewAI automatically keeps track of how many tokens were used
    # across every agent's calls during the whole run -- handy for
    # estimating what a run like this actually costs.
    print("\n=== TOKEN USAGE ===")
    print(result.token_usage)
"""
TRAVEL SUPERVISOR / ROUTER EXAMPLE (LangGraph + Gemini)
=========================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  A traveller types a request, like "find me a flight to Tokyo" or
  "find me a hotel in Kyoto". We don't want to write one giant AI
  prompt that tries to handle both flights AND hotels -- that gets
  messy and gives worse answers. Instead we split the work into two
  specialists:

      - a FLIGHTS specialist, good at flight questions
      - a HOTELS specialist, good at hotel questions

  A third piece, the SUPERVISOR, reads the traveller's request first
  and decides which specialist should answer it. This "read the
  request, then hand off to the right expert" pattern is called a
  SUPERVISOR / ROUTER pattern.

  LangGraph is the library we use to wire these three pieces (the
  supervisor + the two specialists) together into one program, called
  a "graph". Each piece is called a "node". Arrows between nodes
  ("edges") say which node runs next.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add langgraph langchain-google-genai python-dotenv
    2. Get a free Gemini API key from Google AI Studio, then put it in
       a file named ".env" in this same folder (create the file if it
       doesn't exist yet), with this one line inside it:
         GEMINI_API_KEY=your-key-here
    3. Run the script:
         uv run travel_supervisor_router.py
"""

# TypedDict lets us describe the "shape" of the data that will travel
# through our graph -- basically a dictionary where we say up front
# which keys will exist and what type of value each one holds.
from typing import TypedDict

# load_dotenv() (below) reads the ".env" file in this folder and
# copies whatever is in it into the environment variables for this
# run -- so GEMINI_API_KEY ends up available to the script exactly as
# if you'd typed `$env:GEMINI_API_KEY = "..."` yourself, without
# having to do that by hand every time.
from dotenv import load_dotenv

# This is the Gemini chat model wrapper from LangChain. We use it to
# actually send text to Google's Gemini AI and get a text reply back.
from langchain_google_genai import ChatGoogleGenerativeAI

# These are the core LangGraph building blocks:
#   StateGraph -- the object we use to build our graph
#   START, END -- special markers for "where the graph begins" and
#                 "where the graph finishes"
from langgraph.graph import StateGraph, START, END


# Load the ".env" file now, before we create the Gemini model below --
# ChatGoogleGenerativeAI needs GEMINI_API_KEY to already be set by the
# time it's created, so this has to run first.
load_dotenv()


# --------------------------------------------------------------------
# STEP 1: Create ONE Gemini model that every node will share.
# --------------------------------------------------------------------
# There is no need to create a new connection to Gemini for every
# node -- we just build the model object once here at the top, and
# every function below calls this same "llm" object whenever it needs
# to talk to Gemini.
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")


# --------------------------------------------------------------------
# A small helper: safely get plain text out of a Gemini reply.
# --------------------------------------------------------------------
# Usually `answer.content` is just a string. But depending on the
# model and how it responds, Gemini sometimes returns `.content` as a
# LIST of pieces instead (e.g. separate text blocks) -- and calling
# string methods like `.lower()` directly on a list crashes with
# "AttributeError: 'list' object has no attribute 'lower'".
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
# Think of "State" as a form that gets passed from node to node, and
# each node is allowed to fill in more fields on the form as it goes:
#
#   query  -- what the traveller originally asked (filled in by us,
#             before the graph even starts)
#   route  -- which specialist should handle it: "flights" or "hotels"
#             (filled in by the supervisor node)
#   result -- the specialist's actual answer
#             (filled in by whichever specialist runs)
class State(TypedDict):
    query: str
    route: str
    result: str


# --------------------------------------------------------------------
# STEP 3: The supervisor node -- decides WHO should answer.
# --------------------------------------------------------------------
# Every node in LangGraph is just a normal Python function that:
#   - takes the current "state" as its input
#   - returns a dictionary with the fields it wants to update
#
# Here, the supervisor asks Gemini a very narrow question: "is this
# request about flights or hotels?" and asks for a one-word answer so
# it's easy to check.
def supervisor(state: State) -> State:
    # Send a prompt to Gemini asking it to classify the traveller's
    # request as either "flights" or "hotels".
    answer = llm.invoke(
        f"Reply with just one word, 'flights' or 'hotels', "
        f"depending on which one this traveller's request needs:\n{state['query']}"
    )

    # get_text(answer) is the actual text Gemini replied with, always
    # as a plain string (see the helper defined above).
    # We lower-case it and check if the word "flight" appears in it,
    # so small variations like "Flights" or "flight" still match.
    if "flight" in get_text(answer).lower():
        route = "flights"
    else:
        route = "hotels"

    # Send back just the "route" field -- LangGraph will merge this
    # into the overall state automatically.
    return {"route": route}


# --------------------------------------------------------------------
# STEP 4a: The flights specialist -- answers flight-related requests.
# --------------------------------------------------------------------
def flights_agent(state: State) -> State:
    # This node only runs when the supervisor has already decided the
    # request is about flights, so we can safely ask Gemini to act
    # like a flights expert.
    answer = llm.invoke(
        f"You are a flights specialist. Suggest realistic flight options "
        f"(airlines, rough price range, flight time) for this request:\n{state['query']}"
    )
    return {"result": get_text(answer)}


# --------------------------------------------------------------------
# STEP 4b: The hotels specialist -- answers hotel-related requests.
# --------------------------------------------------------------------
def hotels_agent(state: State) -> State:
    answer = llm.invoke(
        f"You are a hotels specialist. Suggest 2-3 hotel options at different "
        f"price points for this request:\n{state['query']}"
    )
    return {"result": get_text(answer)}


# --------------------------------------------------------------------
# STEP 5: The routing function -- tells LangGraph which node is next.
# --------------------------------------------------------------------
# This is NOT itself a graph node. It's a small helper function that
# LangGraph calls right after the supervisor node finishes. It looks
# at the "route" field the supervisor just set, and returns the NAME
# of the next node to run (as a plain string).
def choose_next_node(state: State) -> str:
    if state["route"] == "flights":
        return "flights_agent"
    else:
        return "hotels_agent"


# --------------------------------------------------------------------
# STEP 6: Build the graph -- register the nodes, then connect them.
# --------------------------------------------------------------------
# First we create an empty graph that knows the "State" shape we
# defined above.
graph = StateGraph(State)

# graph.add_node(name, function) registers each Python function above
# as a node with a given name. The name is just a string label we'll
# use when drawing connections (edges) between nodes.
graph.add_node("supervisor", supervisor)
graph.add_node("flights_agent", flights_agent)
graph.add_node("hotels_agent", hotels_agent)

# graph.add_edge(from_node, to_node) draws a fixed, unconditional
# arrow: "always go from this node straight to that node next."
# START is a special built-in node meaning "the graph's entry point."
graph.add_edge(START, "supervisor")

# graph.add_conditional_edges(from_node, decision_function) is
# different -- it says "after this node runs, call decision_function
# to figure out which node to go to next" (rather than always going
# to the same fixed place). This is what makes the routing dynamic.
graph.add_conditional_edges("supervisor", choose_next_node)

# Both specialists lead straight to END once they're done -- END is a
# special built-in node meaning "the graph is finished, stop here."
graph.add_edge("flights_agent", END)
graph.add_edge("hotels_agent", END)

# graph.compile() takes our node + edge definitions and turns them
# into an actual runnable program, stored in "app".
app = graph.compile()


# --------------------------------------------------------------------
# STEP 7: Try it out with two example requests.
# --------------------------------------------------------------------
# This block only runs when you execute this file directly
# (`python3 travel_supervisor_router.py`), not when this file is
# imported by some other script.
if __name__ == "__main__":
    example_requests = [
        "I need to fly from London to Tokyo in early December, economy",
        "Find me a hotel in Kyoto near the train station for 3 nights",
    ]

    for question in example_requests:
        # app.invoke(...) runs the whole graph from START to END, one
        # time, starting with the "query" field set to our question.
        # It returns the final state after every node has run.
        result = app.invoke({"query": question})

        print(f"Q: {question}")
        print(f"-> routed to: {result['route']}")
        print(f"-> answer: {result['result']}\n")
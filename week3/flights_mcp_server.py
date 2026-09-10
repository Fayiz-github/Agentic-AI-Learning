"""
YOUR OWN TOOL, WRAPPED AS A REAL MCP SERVER
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  In earlier scripts, "search_flights" was just a Python function
  living inside the same file as the agent that used it. This script
  turns that same idea into a genuine, standalone MCP SERVER -- a
  separate program that any MCP-compatible client could connect to,
  not just the one script sitting next to it.

  This file, by itself, does nothing when you run it directly except
  sit and wait for an MCP client to connect to it and ask it to do
  something. It's not meant to be run on its own for testing -- the
  companion script (mcp_own_server_client.py) is what actually starts
  this server and talks to it.

  We use FastMCP, part of the official `mcp` Python library, which
  handles almost everything about "being a valid MCP server" for us:
  responding to discovery requests, following the JSON-RPC message
  format MCP requires, and so on. All WE have to write is the actual
  tool function -- the same as writing any other Python function.

HOW THIS SERVER WILL BE STARTED:
  You never run `uv run flights_mcp_server.py` directly. Instead, the
  CLIENT script starts this server itself as a background process and
  talks to it over "stdio" (its standard input/output streams) -- the
  same way your terminal talks to any command-line program. This is
  the standard way to run a *local* MCP server; the DeepWiki example
  used "streamable_http" instead, because that one runs on someone
  else's remote computer.
"""

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# FastMCP is the easiest way to build an MCP server -- you write plain
# functions, decorate them, and it handles all the MCP protocol
# details (message formats, discovery, etc.) for you.
from mcp.server.fastmcp import FastMCP

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")


def get_text(answer) -> str:
    """Same helper as in earlier scripts -- Gemini's `.content` is
    sometimes a plain string, sometimes a list of pieces."""
    if isinstance(answer.content, str):
        return answer.content
    pieces = []
    for item in answer.content:
        if isinstance(item, str):
            pieces.append(item)
        elif isinstance(item, dict) and "text" in item:
            pieces.append(item["text"])
    return "".join(pieces)


# --------------------------------------------------------------------
# STEP 1: Create the server itself, and give it a name.
# --------------------------------------------------------------------
# This name is what shows up when a client asks "who am I talking to?"
# during the MCP connection handshake.
mcp = FastMCP("flights-research-server")


# --------------------------------------------------------------------
# STEP 2: Define a tool, the same way you would for a local agent --
# but the @mcp.tool() decorator (instead of the plain @tool decorator
# from earlier scripts) is what makes this function visible to ANY
# MCP client that connects to this server, not just one script.
# --------------------------------------------------------------------
# The docstring matters just as much here as it did before -- it's
# still what an AI agent reads to decide when this tool is useful.
# The only real difference from earlier scripts: this function now
# lives inside a server that can be reused by completely different
# programs, written by other people, without them copying this code.
@mcp.tool()
def search_flights(destination: str, dates: str) -> str:
    """Look up realistic flight options (airline, rough price, flight
    time) for a trip to the given destination on the given dates."""
    answer = llm.invoke(
        f"You are a flights specialist. Suggest realistic flight options "
        f"(airlines, rough price range, flight time) for a trip to "
        f"{destination} during {dates}."
    )
    return get_text(answer)


# --------------------------------------------------------------------
# STEP 3: Start the server, listening over stdio.
# --------------------------------------------------------------------
# `mcp.run(transport="stdio")` puts this program into "wait for a
# client to talk to me" mode. It reads MCP messages from its own
# standard input, and writes replies to its own standard output --
# which is exactly what happens automatically when another program
# (our client script) starts this file as a subprocess.
if __name__ == "__main__":
    mcp.run(transport="stdio")

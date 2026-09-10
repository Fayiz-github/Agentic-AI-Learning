"""
CONNECTING AN AGENT TO YOUR OWN MCP SERVER (running locally, over stdio)
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  This script is the "client" half of a pair. Its companion file,
  flights_mcp_server.py, defines a single tool (search_flights) as a
  real MCP server. This script:

      1. Starts that server file as a separate background process
      2. Connects to it using the MCP protocol
      3. Discovers its tools (just like the DeepWiki example did)
      4. Builds a normal LangGraph agent using that discovered tool
      5. Asks the agent a question that requires calling it

  The key thing to notice: from the agent's point of view, there is
  NO DIFFERENCE between this and the DeepWiki example. Both times, we
  call client.get_tools() and get back ready-to-use LangChain tools.
  It doesn't matter that one server is a program you wrote yourself,
  running as a subprocess on your own machine, and the other is a
  service running on a remote server owned by someone else -- MCP's
  whole purpose is making both of those look identical to the agent.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add langgraph langchain-google-genai langchain-mcp-adapters mcp python-dotenv
    2. Make sure your ".env" file (in this same folder) has:
         GEMINI_API_KEY=your-key-here
    3. Run the CLIENT script (not the server file directly):
         uv run mcp_own_server_client.py
       This will automatically start flights_mcp_server.py for you as
       a subprocess -- you don't run that file yourself.
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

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
# STEP 1: Describe how to reach our own MCP server.
# --------------------------------------------------------------------
# transport: "stdio" -- this server isn't a URL out on the internet;
#   it's a local Python file. "stdio" tells the client: "start this
#   as a subprocess yourself, and talk to it through its standard
#   input/output," rather than "connect to a URL" like we did for
#   DeepWiki.
# command + args -- literally the command line needed to start the
#   server: run `python flights_mcp_server.py`. `sys.executable` is
#   used instead of the plain word "python" so this works correctly
#   inside a uv-managed virtual environment rather than accidentally
#   using some other Python installed on the system.
# env -- IMPORTANT: MCP does NOT hand your whole environment over to
#   a server subprocess by default, on purpose -- a server is a
#   separate, potentially untrusted program, so it shouldn't
#   automatically see every secret sitting in your shell. Since our
#   OWN server genuinely needs a Gemini key to do its job, we pass
#   that one variable through explicitly, rather than everything.
mcp_servers = {
    "flights": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["flights_mcp_server.py"],
        "env": {
            "GOOGLE_API_KEY": os.environ.get("GOOGLE_API_KEY", ""),
        },
    }
}


async def main():
    # --------------------------------------------------------------------
    # STEP 2: Connect (this starts flights_mcp_server.py as a
    # subprocess automatically) and discover its tools.
    # --------------------------------------------------------------------
    client = MultiServerMCPClient(mcp_servers)
    tools = await client.get_tools()

    print(f"Discovered {len(tools)} tool(s) from our own flights MCP server:")
    for t in tools:
        print(f"  - {t.name}: {t.description}")
    print()

    # --------------------------------------------------------------------
    # STEP 3: Build the agent exactly as before.
    # --------------------------------------------------------------------
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt="You are a helpful travel assistant. Use your tools to answer flight questions.",
    )

    # --------------------------------------------------------------------
    # STEP 4: Ask it something that requires the tool -- this time,
    # fully specified (departure city + exact dates), so there's no
    # missing detail left for the agent to hesitate on or ask about.
    # --------------------------------------------------------------------
    question = (
        "I'm flying from New York (JFK) to Lisbon, Portugal, departing "
        "June 10 and returning June 17. What are some flight options?"
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    final_message = result["messages"][-1]
    print("=== ANSWER ===")
    print(get_text(final_message))

    # --------------------------------------------------------------------
    # STEP 5: Check directly whether the tool was actually called,
    # rather than just guessing from how the answer reads. This counts
    # every tool call across the whole conversation trace, the same
    # way earlier scripts did.
    # --------------------------------------------------------------------
    messages_with_tool_calls = [m for m in result["messages"] if getattr(m, "tool_calls", None)]
    total_tool_calls = sum(len(m.tool_calls) for m in messages_with_tool_calls)
    print(f"\nTool calls made: {total_tool_calls}")


if __name__ == "__main__":
    asyncio.run(main())
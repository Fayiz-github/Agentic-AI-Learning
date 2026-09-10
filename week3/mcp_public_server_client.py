"""
CONNECTING AN AGENT TO A PUBLIC MCP SERVER (DeepWiki)
=====================================================================
WHAT THIS SCRIPT DOES, IN PLAIN WORDS:

  So far, every "tool" in earlier scripts was a Python function you
  wrote yourself, living inside the same file as your agent. This
  script is different: it connects to a REAL, SEPARATE MCP SERVER
  running on someone else's computer, out on the internet -- and lets
  an AI agent use ITS tools, without you writing any of the tool code
  yourself.

  The server we're connecting to is DeepWiki (https://mcp.deepwiki.com).
  It's a free, public MCP server that can answer questions about any
  public GitHub repository. It offers tools like "read the docs for
  this repo" and "ask a question about this repo's code."

  Two Python libraries do the actual work here:
    - `mcp`                    -- the official MCP protocol library
    - `langchain-mcp-adapters` -- converts an MCP server's tools into
                                   the same kind of "tool" object
                                   LangGraph agents already know how
                                   to use (the same @tool shape you've
                                   seen in earlier scripts)

  Once converted, using an MCP server's tools looks EXACTLY like using
  your own hand-written tools -- that's the whole point of MCP: it's
  a standard shape, so any MCP-compatible agent can use any
  MCP-compatible server without custom integration code.

HOW TO RUN THIS SCRIPT:
    1. Install the required packages:
         uv add langgraph langchain-google-genai langchain-mcp-adapters mcp python-dotenv
    2. Get a free Gemini API key from Google AI Studio, then put it in
       a file named ".env" in this same folder, with this one line:
         GEMINI_API_KEY=your-key-here
    3. Run the script:
         uv run mcp_public_server_client.py
"""

import asyncio

from dotenv import load_dotenv

# MultiServerMCPClient is how we connect to one or more MCP servers at
# once. "Multi" because a real app often talks to several MCP servers
# together -- here we're only using one, but the same object would
# work with more.
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")


# --------------------------------------------------------------------
# A small helper: safely get plain text out of a Gemini reply.
# --------------------------------------------------------------------
# (Same reasoning as in earlier scripts: Gemini's `.content` is
# sometimes a plain string, sometimes a list of pieces -- this always
# returns one clean string either way.)
def get_text(answer) -> str:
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
# STEP 1: Describe the MCP server(s) we want to connect to.
# --------------------------------------------------------------------
# This is just a dictionary of connection details -- no network call
# happens yet, we're only describing WHERE the server lives and HOW
# to talk to it.
#
#   "deepwiki"          -- our own name for this connection (used only
#                           in our own code/logs, not sent anywhere)
#   transport            -- "streamable_http" means: talk to this
#                           server over a normal HTTPS URL, the same
#                           way a web browser would. (The other common
#                           option, "stdio", is for servers that run
#                           as a local program on your own machine --
#                           we'll use that one in the next script.)
#   url                   -- DeepWiki's public, no-signup-required
#                           MCP endpoint
mcp_servers = {
    "deepwiki": {
        "transport": "streamable_http",
        "url": "https://mcp.deepwiki.com/mcp",
    }
}


async def main():
    # --------------------------------------------------------------------
    # STEP 2: Connect, and ask the server what tools it offers.
    # --------------------------------------------------------------------
    # Creating the client object doesn't connect by itself -- the
    # actual network connection happens the moment we ask it for
    # tools, below.
    client = MultiServerMCPClient(mcp_servers)

    # get_tools() does the real work: it connects to every server
    # listed in mcp_servers, asks each one "what tools do you offer?"
    # (this is the MCP "discovery" step), and converts every tool it
    # finds into a LangChain tool object -- the same shape as the
    # @tool-decorated functions you've written by hand in earlier
    # scripts. From this point on, our agent can't even tell the
    # difference between "a tool someone else built on a server
    # somewhere" and "a tool I wrote myself."
    tools = await client.get_tools()

    print(f"Discovered {len(tools)} tool(s) from the DeepWiki MCP server:")
    for t in tools:
        print(f"  - {t.name}: {t.description}")
    print()

    # --------------------------------------------------------------------
    # STEP 3: Build a normal LangGraph agent, exactly like before --
    # just handing it MCP-sourced tools instead of hand-written ones.
    # --------------------------------------------------------------------
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=(
            "You are a helpful research assistant. Use your tools to answer "
            "questions about public GitHub repositories."
        ),
    )

    # --------------------------------------------------------------------
    # STEP 4: Ask it a real question.
    # --------------------------------------------------------------------
    question = (
        "Using the modelcontextprotocol/python-sdk repository, what is "
        "this repository for, in 2-3 sentences?"
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    final_message = result["messages"][-1]
    print("=== ANSWER ===")
    print(get_text(final_message))


if __name__ == "__main__":
    asyncio.run(main())

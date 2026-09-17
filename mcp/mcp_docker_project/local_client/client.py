"""
Local MCP Client Demonstration Script
======================================
This script connects to the containerized MCP Server running in Docker at:
    http://localhost:8081/sse

Workflow:
---------
Step 1: Connect via Server-Sent Events (SSE) and initialize the MCP session.
Step 2: Automatically discover all available tools registered in the Docker container.
Step 3: Test each of the 5 tools across:
        - Public Web APIs (Weather, Currency)
        - Private Internal Microservices (Customer profile, Order history)
        - Local Offline AI RAG (Company policy search)
"""

import asyncio
import sys
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client

# On Windows terminals, ensure stdout/stderr handle UTF-8 properly without crashing on symbols
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Docker container exposes its port 8080 as host port 8081
MCP_SERVER_URL = "http://localhost:8081/sse"


async def run_local_client():
    print(f"[*] Connecting to MCP server at {MCP_SERVER_URL}...")

    # Establish an SSE transport connection to the Docker container
    async with sse_client(MCP_SERVER_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:

            # -------------------------------------------------------------
            # Step 1: Handshake & Initialize
            # -------------------------------------------------------------
            await session.initialize()
            print("[✓] Connected & Initialized MCP Session!\n")

            # -------------------------------------------------------------
            # Step 2: Tool Discovery
            # -------------------------------------------------------------
            tools_response = await session.list_tools()
            print(f"=== Discovered {len(tools_response.tools)} Tools in Docker Container ===")
            for tool in tools_response.tools:
                # Print tool name and the first sentence of its description
                first_sentence = tool.description.split('.')[0] if tool.description else ""
                print(f"  • {tool.name}: {first_sentence}")
            print("=" * 60 + "\n")

            # -------------------------------------------------------------
            # Step 3: Call Each Tool
            # -------------------------------------------------------------

            # --- Tool 1: Live Weather API ---
            print("▶ Calling Tool 1 (Public API): get_weather('Tokyo')")
            res1 = await session.call_tool("get_weather", arguments={"city": "Tokyo"})
            print(f"  Result: {res1.content[0].text}\n")

            # --- Tool 2: Currency Converter API ---
            print("▶ Calling Tool 2 (Public API): convert_currency(100, 'USD', 'EUR')")
            res2 = await session.call_tool(
                "convert_currency",
                arguments={"amount": 100, "from_curr": "USD", "to_curr": "EUR"}
            )
            print(f"  Result: {res2.content[0].text}\n")

            # --- Tool 3: Internal Customer Profile ---
            print("▶ Calling Tool 3 (FastAPI DB): get_customer_profile('C101')")
            res3 = await session.call_tool("get_customer_profile", arguments={"customer_id": "C101"})
            print(f"  Result: {res3.content[0].text}\n")

            # --- Tool 4: Internal Customer Orders ---
            print("▶ Calling Tool 4 (FastAPI DB): get_customer_orders('C101', limit=2)")
            res4 = await session.call_tool(
                "get_customer_orders",
                arguments={"customer_id": "C101", "limit": 2}
            )
            print(f"  Result: {res4.content[0].text}\n")

            # --- Tool 5: Semantic RAG Retrieval ---
            query = "What perks do platinum members get?"
            print(f"▶ Calling Tool 5 (HuggingFace RAG): search_knowledge_base('{query}')")
            res5 = await session.call_tool(
                "search_knowledge_base",
                arguments={"query": query, "top_k": 1}
            )
            print(f"  Result:\n{res5.content[0].text}\n")


async def main():
    """Entry point with automatic retry handling for container warm-up."""
    max_retries = 4
    for attempt in range(1, max_retries + 1):
        try:
            await run_local_client()
            return
        except Exception as e:
            err_text = str(e).lower()
            is_conn_error = any(kw in err_text for kw in ["connect", "refused", "disconnected", "remoteprotocolerror"])
            if attempt < max_retries and is_conn_error:
                print(f"[*] Server warming up (attempt {attempt}/{max_retries}). Retrying in 2 seconds...\n")
                await asyncio.sleep(2)
            elif is_conn_error:
                print(f"\n[!] Connection Error: Could not connect to {MCP_SERVER_URL}.")
                print("    1. Make sure Docker Desktop is open and running.")
                print("    2. Start the services with: docker compose up --build")
                return
            else:
                raise


if __name__ == "__main__":
    asyncio.run(main())

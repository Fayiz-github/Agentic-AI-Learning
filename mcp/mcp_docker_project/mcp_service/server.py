"""
Containerized Model Context Protocol (MCP) Server
=================================================
This server exposes 5 capabilities ("tools") to AI Agents over Server-Sent Events (SSE).

Architecture Overview:
----------------------
1. Protocol: Model Context Protocol (MCP)
   - Standardized protocol allowing LLMs / Agents to safely discover and call tools.
   - Transport: SSE (Server-Sent Events) on port 8080, accessible across network boundaries.

2. Tool Diversity:
   - Tool 1 (Public API): Live Weather from Open-Meteo
   - Tool 2 (Public API): Real-time Currency Conversion from European Central Bank (Frankfurter API)
   - Tool 3 (Internal DB): Fetch Customer Profile from our FastAPI service (`http://db-service:8000`)
   - Tool 4 (Internal DB): Fetch Customer Order History from our FastAPI service
   - Tool 5 (Local AI RAG): Dense vector search over company policies using Hugging Face embeddings
"""

import os
import asyncio
import urllib.parse
import httpx
from mcp.server.fastmcp import FastMCP
from hf_rag import semantic_rag_search

# Inside the Docker bridge network, 'db-service' resolves directly to the database container.
# If run outside Docker, it falls back to localhost:8000.
DB_SERVICE_URL = os.environ.get("DB_SERVICE_URL", "http://db-service:8000")

# Initialize the FastMCP server listening on 0.0.0.0:8080 inside the container
mcp = FastMCP("DockerizedMCPServer", host="0.0.0.0", port=8080)


# =============================================================================
# TOOL 1: Public Weather API (Open-Meteo)
# =============================================================================
@mcp.tool()
async def get_weather(city: str) -> str:
    """
    Fetch live weather, temperature, and wind speed for any city in the world.
    Uses the free Open-Meteo public API (no API key required).
    """
    # 1. Validate input
    if not city or not city.strip():
        return "Error: City name cannot be empty."

    cleaned_city = city.strip()

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            # Step A: Geocode city name to latitude and longitude coordinates
            geo_response = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": cleaned_city, "count": 1, "language": "en", "format": "json"}
            )
            if geo_response.status_code != 200:
                return f"Error: Weather service returned HTTP {geo_response.status_code}"

            geo_data = geo_response.json()
            if not geo_data.get("results"):
                return f"City '{cleaned_city}' not found."

            location = geo_data["results"][0]

            # Step B: Fetch current weather using coordinates
            weather_response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": "temperature_2m,wind_speed_10m"
                }
            )
            if weather_response.status_code != 200:
                return f"Error: Forecast service returned HTTP {weather_response.status_code}"

            current_conditions = weather_response.json().get("current", {})
            country_suffix = f", {location['country']}" if location.get("country") else ""
            temp = current_conditions.get("temperature_2m", "N/A")
            wind = current_conditions.get("wind_speed_10m", "N/A")

            return f"{location['name']}{country_suffix}: Temp: {temp}°C, Wind: {wind} km/h"

        except Exception as e:
            return f"Weather service error: {e}"


# =============================================================================
# TOOL 2: Public Currency Converter API (Frankfurter / European Central Bank)
# =============================================================================
@mcp.tool()
async def convert_currency(amount: float, from_curr: str, to_curr: str) -> str:
    """
    Convert monetary amounts between currencies using official European Central Bank rates.
    Uses the free Frankfurter public API (e.g., from_curr='USD', to_curr='EUR').
    """
    # 1. Validate inputs
    if amount < 0:
        return "Error: Amount cannot be negative."

    from_clean = from_curr.strip().upper()
    to_clean = to_curr.strip().upper()

    if not from_clean or not to_clean:
        return "Error: Currency codes cannot be empty."

    # 2. Identity conversion check (e.g. USD to USD)
    if from_clean == to_clean:
        return f"{amount} {from_clean} = {amount} {to_clean} (Same currency)"

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            # Fetch latest rates from Frankfurter API
            response = await client.get(
                "https://api.frankfurter.app/latest",
                params={"amount": amount, "from": from_clean, "to": to_clean},
                follow_redirects=True
            )
            if response.status_code != 200:
                return f"Error: HTTP {response.status_code} — {response.text}"

            data = response.json()
            rate = data.get("rates", {}).get(to_clean)

            if rate is None:
                return f"Error: Rate for '{to_clean}' is not available."

            return f"{amount} {from_clean} = {rate} {to_clean} (Exchange Date: {data.get('date')})"

        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"


# =============================================================================
# TOOL 3: Internal FastAPI Database (Customer Profile Lookup)
# =============================================================================
@mcp.tool()
async def get_customer_profile(customer_id: str) -> str:
    """
    Query our private internal corporate database to retrieve customer profile details.
    Sample IDs available in test database: 'C101' (Alice Johnson), 'C102' (Bob Smith).
    """
    if not customer_id or not customer_id.strip():
        return "Error: Customer ID cannot be empty."

    # URL-encode ID to prevent path injection or routing errors with spaces/symbols
    safe_id = urllib.parse.quote(customer_id.strip(), safe="")

    async with httpx.AsyncClient(timeout=8.0) as client:
        try:
            response = await client.get(f"{DB_SERVICE_URL}/customers/{safe_id}")

            if response.status_code == 404:
                return f"Customer '{customer_id}' not found in database."
            if response.status_code != 200:
                return f"Error: DB service returned HTTP {response.status_code}"

            data = response.json()
            return (
                f"Customer Record -> ID: {data['id']}, Name: {data['name']}, "
                f"Tier: {data['tier']}, Email: {data['email']}"
            )
        except Exception as e:
            return f"Database service error: {e}"


# =============================================================================
# TOOL 4: Internal FastAPI Database (Customer Orders History)
# =============================================================================
@mcp.tool()
async def get_customer_orders(customer_id: str, limit: int = 5) -> str:
    """
    Query our private internal corporate database to list recent orders for a customer.
    Limit specifies maximum number of orders to return (default is 5).
    """
    if not customer_id or not customer_id.strip():
        return "Error: Customer ID cannot be empty."
    if limit <= 0:
        return "Error: limit must be greater than 0."

    async with httpx.AsyncClient(timeout=8.0) as client:
        try:
            response = await client.get(
                f"{DB_SERVICE_URL}/orders",
                params={"customer_id": customer_id.strip(), "limit": limit}
            )
            if response.status_code == 404:
                return f"No orders found for customer {customer_id}."
            if response.status_code != 200:
                return f"Error: DB service returned HTTP {response.status_code}"

            orders = response.json()
            if not orders:
                return f"No orders found for customer {customer_id}."

            # Format list of orders cleanly
            formatted_orders = [
                f"• Order #{order['order_id']}: ${order['amount']:.2f} ({order['status']})"
                for order in orders
            ]
            return "\n".join(formatted_orders)

        except Exception as e:
            return f"Database service error: {e}"


# =============================================================================
# TOOL 5: Local RAG (Hugging Face Dense Policy Retrieval)
# =============================================================================
@mcp.tool()
async def search_knowledge_base(query: str, top_k: int = 2) -> str:
    """
    Perform semantic vector search over company policies (returns, cancellations, VIP perks).
    Uses a local Hugging Face Sentence Transformers model (runs on CPU without external APIs).
    """
    if not query or not query.strip():
        return "Error: Query cannot be empty."
    if top_k <= 0:
        return "Error: top_k must be greater than 0."

    # Dense vector encoding is CPU-intensive. Running it in a thread executor
    # prevents blocking the server's asynchronous event loop!
    loop = asyncio.get_running_loop()
    results = await loop.run_in_executor(None, lambda: semantic_rag_search(query.strip(), top_k=top_k))

    if not results:
        return "No relevant documents found."

    formatted_docs = []
    for doc in results:
        formatted_docs.append(
            f"[{doc['doc_id']}] {doc['topic']} (Score: {doc['similarity']}):\n{doc['content']}"
        )

    return "\n\n".join(formatted_docs)


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    # Start the FastMCP server with SSE (Server-Sent Events) transport on port 8080
    print("[*] Starting FastMCP Server on 0.0.0.0:8080 (SSE Transport)...")
    mcp.run(transport="sse")

# 🐳 Containerized Model Context Protocol (MCP) Server & Client

A complete, production-grade implementation of the **Model Context Protocol (MCP)** running inside **Docker** with **Server-Sent Events (SSE)** transport.

This project demonstrates how AI agents can securely discover and execute tools spanning:
1. **Public Web APIs** (Live Weather, Real-Time Currency Exchange)
2. **Private Microservices & Databases** (Internal FastAPI service with SQLite)
3. **Local AI & Semantic RAG** (Hugging Face Dense Vector Search running on CPU)

---

## 🏛️ Architecture Overview

```
+-------------------------------------------------------------------------+
|                              HOST MACHINE                               |
|                                                                         |
|   +-----------------------------------------------------------------+   |
|   |                       Local MCP Client                          |   |
|   |                  (local_client/client.py)                       |   |
|   +-----------------------------------------------------------------+   |
|                                    │                                    |
|                        Connects over SSE (HTTP)                         |
|                       http://localhost:8081/sse                         |
|                                    ▼                                    |
|   +-----------------------------------------------------------------+   |
|   |               DOCKER BRIDGE NETWORK (Internal)                  |   |
|   |                                                                 |   |
|   |   +─────────────────────────────────────────────────────────+   |   |
|   |   |  Service 1: FastMCP Server (Port 8080 -> Host 8081)     |   |   |
|   |   |                                                         |   |   |
|   |   |  • get_weather             ──> Open-Meteo Public API    |   |   |
|   |   |  • convert_currency        ──> Frankfurter / ECB API    |   |   |
|   |   |  • search_knowledge_base   ──> Hugging Face MiniLM RAG  |   |   |
|   |   |                                                         |   |   |
|   |   |  • get_customer_profile ──┐                             |   |   |
|   |   |  • get_customer_orders  ──┤                             |   |   |
|   |   +───────────────────────────┼─────────────────────────────+   |   |
|   |                               │ Calls http://db-service:8000    |   |
|   |                               ▼                                 |   |
|   |   +─────────────────────────────────────────────────────────+   |   |
|   |   |  Service 2: Internal Database Service (FastAPI + SQLite)|   |   |
|   |   |                                                         |   |   |
|   |   |  • GET /health                                          |   |   |
|   |   |  • GET /customers/{id}     ──> store.db (customers)    |   |   |
|   |   |  • GET /orders?customer_id ──> store.db (orders)       |   |   |
|   |   +─────────────────────────────────────────────────────────+   |   |
|   +-----------------------------------------------------------------+   |
+-------------------------------------------------------------------------+
```

---

## 🛠️ The 5 Tools Discovered by the Agent

| # | Tool Name | Category | Provider | What It Does |
|---|-----------|----------|----------|--------------|
| **1** | `get_weather` | Public API | Open-Meteo | Fetches live temperature and wind speed for any city without requiring an API key. |
| **2** | `convert_currency` | Public API | Frankfurter / ECB | Converts currencies using official European Central Bank reference exchange rates. |
| **3** | `get_customer_profile` | Internal DB | FastAPI Microservice | Fetches customer ID, name, membership tier, and email from internal SQLite database. |
| **4** | `get_customer_orders` | Internal DB | FastAPI Microservice | Lists recent orders and delivery statuses for a customer. |
| **5** | `search_knowledge_base` | Local AI RAG | Hugging Face Sentence Transformers | Performs dense vector search over company policies (returns, VIP perks, cancellation). |

---

## 📁 Project Structure

```text
mcp_docker_project/
├── README.md                  # Project documentation (this file)
├── docker-compose.yml         # Multi-container orchestration & networking
│
├── db_service/                # Microservice 1: Internal Database
│   ├── Dockerfile             # Python 3.11-slim container definition
│   ├── requirements.txt       # fastapi, uvicorn
│   ├── main.py                # FastAPI endpoints and SQLite seed data
│   └── .dockerignore          # Excludes caches, venvs, and local DB files
│
├── mcp_service/               # Microservice 2: FastMCP Server
│   ├── Dockerfile             # Multi-stage image with pre-cached HF model
│   ├── requirements.txt       # mcp[cli], sentence-transformers, httpx
│   ├── server.py              # FastMCP server registering the 5 tools
│   ├── hf_rag.py              # Dense vector search & cosine similarity
│   └── .dockerignore          # Build cache exclusions
│
└── local_client/              # Host Client: Consumes the MCP Server
    ├── requirements.txt       # mcp client library
    └── client.py              # Connects via SSE, lists tools, executes calls
```

---

## 🚀 Quick Start Guide

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
- Python 3.11+ (or [uv](https://github.com/astral-sh/uv) package runner).

---

### Step 1: Start the Dockerized Services
From the root of `mcp_docker_project/`, run:

```bash
docker compose up --build -d
```

Docker will:
1. Build both containers (`db_service` and `mcp_service`).
2. Pre-download the Hugging Face embedding model during the build phase so container startup is instant.
3. Verify that `db-service` is healthy before starting `mcp-server`.

To inspect running containers:
```bash
docker compose ps
```

---

### Step 2: Run the Local Client Test
Open a terminal in `local_client/` and run:

```bash
uv run python client.py
```
*(Or with standard Python: `python client.py` after `pip install -r requirements.txt`)*

---

### Sample Output

```text
[*] Connecting to MCP server at http://localhost:8081/sse...
[✓] Connected & Initialized MCP Session!

=== Discovered 5 Tools in Docker Container ===
  • get_weather: Fetch live weather, temperature, and wind speed for any city in the world
  • convert_currency: Convert monetary amounts between currencies using official European Central Bank rates
  • get_customer_profile: Query our private internal corporate database to retrieve customer profile details
  • get_customer_orders: Query our private internal corporate database to list recent orders for a customer
  • search_knowledge_base: Perform semantic vector search over company policies (returns, cancellations, VIP perks)
============================================================

▶ Calling Tool 1 (Public API): get_weather('Tokyo')
  Result: Tokyo, Japan: Temp: 24.9°C, Wind: 7.4 km/h

▶ Calling Tool 2 (Public API): convert_currency(100, 'USD', 'EUR')
  Result: 100.0 USD = 86.68 EUR (Exchange Date: 2026-09-16)

▶ Calling Tool 3 (FastAPI DB): get_customer_profile('C101')
  Result: Customer Record -> ID: C101, Name: Alice Johnson, Tier: Platinum, Email: alice@company.com

▶ Calling Tool 4 (FastAPI DB): get_customer_orders('C101', limit=2)
  Result: • Order #ORD-501: $349.50 (Delivered)
• Order #ORD-502: $89.00 (Shipped)

▶ Calling Tool 5 (HuggingFace RAG): search_knowledge_base('What perks do platinum members get?')
  Result:
[KB-02] VIP Perks (Score: 0.4676):
Platinum tier customers receive free next-day express shipping and 5% store cashback.
```

---

## 🧠 Key Technical Concepts

### 1. What is Model Context Protocol (MCP)?
MCP is an open standard introduced by Anthropic that allows AI models and agent frameworks (like LangChain, LangGraph, AutoGen, Claude Desktop) to connect to tools, resources, and prompts via standardized clients and servers.

### 2. Why Run MCP over SSE in Docker?
* **STDIO Transport**: Great for local desktop tools where the agent launches the server process locally via subprocess.
* **SSE (Server-Sent Events) Transport**: Ideal for networked microservices. Running the MCP server in Docker allows you to deploy tools in isolated environments, scale them independently, and access them across networks.

### 3. How Does Internal Docker Communication Work?
* The `mcp-server` communicates with `db-service` using Docker's internal DNS: `http://db-service:8000`.
* The database service is not exposed to the outside world except through the tools governed by the MCP server.

### 4. How Does Offline Semantic RAG Work?
* Instead of relying on paid external APIs (e.g., OpenAI embeddings), we use `sentence-transformers/all-MiniLM-L6-v2`.
* It encodes text into normalized 384-dimensional vectors.
* Cosine similarity is computed via dot product: $\text{Cosine Similarity} = \mathbf{A} \cdot \mathbf{B}$.
* The model is pre-cached inside the Docker image during `docker build`, so inference runs completely offline and CPU-friendly.

---

## 🛑 Stopping the Stack

To shut down all containers and clean up the network:
```bash
docker compose down
```

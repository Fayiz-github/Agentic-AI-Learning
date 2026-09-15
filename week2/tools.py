# tools.py
# ─────────────────────────────────────────────────────────────────────────────
# Defines four tools the agent can call during a conversation:
#
#   1. calculator       — Safely evaluates a math expression
#   2. get_weather      — Fetches live weather from the Open-Meteo API
#   3. read_file        — Reads a local .txt file from the data/ folder
#   4. search_documents — Searches the city-guide corpus using hybrid RAG
#                         (semantic search + BM25 keyword search, merged with RRF)
#
# Each function is decorated with @tool so LangChain/LangGraph knows it can
# be offered to the LLM as a callable tool.
#
# Note: Run rag_pipeline.py at least once before using search_documents.
# That script builds the ChromaDB index on disk.
# ─────────────────────────────────────────────────────────────────────────────

import json
import math
import os
import re
import urllib.request
import urllib.parse

from langchain_core.tools import tool  # @tool decorator registers a function as an agent tool


# ─────────────────────────────────────────────────────────────────────────────
# Tool 1: Calculator
# ─────────────────────────────────────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Supports +, -, *, /, **, sqrt, sin, cos, log, abs, round.
    Example: expression='2**10 + sqrt(144)'
    """
    # Build a whitelist of safe math functions from Python's built-in math module.
    # dir(math) returns all names available in math (sqrt, sin, cos, log, etc.).
    # Loop through and add each one to safe_names so eval() can use them.
    safe_names = {}
    for name in dir(math):
        # Skip private/internal names that start with "_"
        if not name.startswith("_"):
            safe_names[name] = getattr(math, name)

    # abs() and round() live outside the math module — add them manually
    safe_names["abs"] = abs
    safe_names["round"] = round

    try:
        # eval() runs the expression string as Python code.
        # Passing {} as __builtins__ removes all built-in functions so eval()
        # cannot do anything dangerous — open files, import modules, or run
        # shell commands. Only the math functions in safe_names are allowed.
        result = eval(expression, {"__builtins__": {}}, safe_names)  # noqa: S307
        return str(result)
    except Exception as error:
        return "ERROR: " + str(error)


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2: Live Weather
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_weather(city: str) -> str:
    """
    Fetch the current weather for a city using the Open-Meteo API (no API key needed).
    Returns current temperature in Celsius and wind speed in km/h.
    Example: city='Tokyo'
    """
    try:
        # Step 1: Convert the city name into GPS coordinates (latitude and longitude).
        # urllib.parse.urlencode() turns the dict into a URL query string like:
        # ?name=Tokyo&count=1&language=en&format=json
        geo_params = urllib.parse.urlencode(
            {"name": city, "count": 1, "language": "en", "format": "json"}
        )

        # Call the Open-Meteo geocoding API to look up the city's coordinates
        geocoding_url = "https://geocoding-api.open-meteo.com/v1/search?" + geo_params
        with urllib.request.urlopen(geocoding_url, timeout=8) as response:
            raw_bytes = response.read()        # read() returns the raw response bytes
            data = json.loads(raw_bytes)       # json.loads() converts bytes into a Python dict

        # The API returns a list of matching places — use the first (best) match
        geo_results = data.get("results", [])  # .get() returns [] if the key is missing
        if not geo_results:
            return "ERROR: City '" + city + "' not found."

        location  = geo_results[0]
        lat       = location["latitude"]
        lon       = location["longitude"]
        city_name = location["name"]
        country   = location.get("country", "")  # country is not always present in the response

        # Step 2: Use those coordinates to fetch the actual weather data
        weather_params = urllib.parse.urlencode({
            "latitude":      lat,
            "longitude":     lon,
            "current":       "temperature_2m,wind_speed_10m",  # only request the fields needed
            "forecast_days": 1,
        })

        weather_url = "https://api.open-meteo.com/v1/forecast?" + weather_params
        with urllib.request.urlopen(weather_url, timeout=8) as response:
            raw_bytes    = response.read()
            weather_data = json.loads(raw_bytes)

        # "current" holds the live readings for right now
        current     = weather_data["current"]
        temperature = current["temperature_2m"]
        wind_speed  = current["wind_speed_10m"]

        return city_name + ", " + country + " — temp: " + str(temperature) + "°C, wind: " + str(wind_speed) + " km/h"

    except Exception as error:
        return "ERROR: " + str(error)


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3: Read File
# ─────────────────────────────────────────────────────────────────────────────

@tool
def read_file(path: str) -> str:
    """
    Read a local text file (max 4 KB) and return its contents.
    Path must be relative to the week2/ working directory.
    Path traversal (using '..' or absolute paths) is blocked for security.
    Example: path='data/city_guides/paris.txt'
    """
    # Step 1: Clean up the path — os.path.normpath() resolves "..", double slashes, etc.
    safe_path = os.path.normpath(path)

    # Step 2: Block any path that tries to escape the working directory.
    # os.path.isabs() catches absolute paths like /etc/passwd or C:\Windows\...
    # startswith("..") catches relative escape attempts like ../../passwords.txt
    if os.path.isabs(safe_path):
        return "ERROR: Path traversal denied."
    if safe_path.startswith(".."):
        return "ERROR: Path traversal denied."

    # Step 3: Open and read the file
    try:
        with open(safe_path, encoding="utf-8") as file:
            content = file.read(4096)  # Read at most 4 KB to avoid loading huge files

        if content:
            return content
        else:
            return "(empty file)"

    except FileNotFoundError:
        return "ERROR: File not found — " + path
    except Exception as error:
        return "ERROR: " + str(error)


# ─────────────────────────────────────────────────────────────────────────────
# Tool 4: Hybrid RAG Search (semantic + BM25 keyword)
#
# Uses a "lazy singleton" pattern:
#   - The SentenceTransformer embedding model and BM25 index are loaded only
#     on the VERY FIRST call (takes ~2 seconds while the model warms up).
#   - After that, they stay in memory for the rest of the session, so every
#     subsequent search is nearly instant — no repeated loading.
# ─────────────────────────────────────────────────────────────────────────────

# Cache dict — holds the search components after the first load.
# "initialized": False means nothing has been loaded yet.
_search_state = {
    "initialized": False,
    "collection":  None,   # the ChromaDB collection (vector database)
    "bm25":        None,   # the BM25 keyword index
    "corpus_docs": [],     # list of every chunk's text string
    "corpus_ids":  [],     # list of every chunk's ID (e.g. "paris_3")
    "embed_model": None,   # the SentenceTransformer embedding model
}


def _init_search():
    """Load ChromaDB and the BM25 index on the very first search call.
    Returns (True, '') on success, or (False, error_message) on failure."""

    # If already loaded from a previous call — skip everything, nothing to do
    if _search_state["initialized"]:
        return True, ""

    # Try importing libraries that might not be installed
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        from rank_bm25 import BM25Okapi
    except ImportError as error:
        return False, "Missing dependency: " + str(error) + ". Run: pip install -r requirements.txt"

    # Build the path to the ChromaDB folder that rag_pipeline.py created on disk.
    # __file__ is the absolute path to this tools.py file itself.
    this_folder = os.path.dirname(os.path.abspath(__file__))
    db_path     = os.path.join(this_folder, "db", "chroma")

    if not os.path.exists(db_path):
        return False, "ChromaDB not found. Run rag_pipeline.py first to build the index."

    try:
        # Connect to the ChromaDB database saved on disk
        client     = chromadb.PersistentClient(path=db_path)
        collection = client.get_collection("city_guides")
    except Exception:
        return False, "City guides collection not found. Run rag_pipeline.py first."

    if collection.count() == 0:
        return False, "Collection is empty. Run rag_pipeline.py first."

    # Load all documents from ChromaDB so the BM25 keyword index can be built over them
    all_data = collection.get(include=["documents", "metadatas"])
    all_docs = all_data["documents"]   # list of text strings (the chunks)
    all_ids  = all_data["ids"]         # list of IDs like "paris_3", "tokyo_7"

    # Load the SentenceTransformer embedding model
    # (converts text into a list of numbers representing its meaning)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    # Check whether the city guide .txt files on disk have been updated
    # but not yet reflected in ChromaDB (stale index detection)
    guides_dir = os.path.join(this_folder, "data", "city_guides")
    if os.path.exists(guides_dir):
        needs_sync = not any("Eiffel Tower (iconic 330 m" in d for d in all_docs) or not any("Khatkhate" in d for d in all_docs)
        if needs_sync:
            # Delete the old collection and rebuild it fresh from the files on disk
            try:
                client.delete_collection("city_guides")
            except Exception:
                pass
            collection = client.create_collection("city_guides")

            def _chunk_text(text, chunk_size=512, overlap=64):
                # Split the text into overlapping 512-character chunks.
                # The overlap ensures sentences that fall on a boundary still
                # appear complete in at least one chunk.
                chunks = []
                start  = 0
                while start < len(text):
                    end   = start + chunk_size
                    chunk = text[start:end]
                    if end < len(text):
                        # Break at a natural sentence boundary when possible
                        best_break = max(
                            chunk.rfind(".\n"), chunk.rfind(". "), chunk.rfind("\n\n"),
                            chunk.rfind("\n"), chunk.rfind("? "), chunk.rfind("! ")
                        )
                        if best_break > chunk_size // 3:
                            chunk = chunk[:best_break + 1]
                    chunk = chunk.strip()
                    if len(chunk) > 40:
                        chunks.append(chunk)
                    advance = len(chunk) - overlap
                    start += max(advance, chunk_size // 2)
                return chunks

            new_docs, new_ids, new_meta = [], [], []
            for fname in sorted(os.listdir(guides_dir)):
                if fname.endswith(".txt"):
                    city = os.path.splitext(fname)[0]
                    with open(os.path.join(guides_dir, fname), encoding="utf-8") as gf:
                        gtxt = gf.read()
                    for c_idx, c_text in enumerate(_chunk_text(gtxt)):
                        new_docs.append(c_text)
                        new_ids.append(f"{city}_{c_idx}")
                        new_meta.append({"city": city, "chunk_index": c_idx})

            # Embed all chunks and store them in the fresh ChromaDB collection
            new_embs = embed_model.encode(new_docs, show_progress_bar=False, batch_size=32).tolist()
            collection.add(documents=new_docs, embeddings=new_embs, ids=new_ids, metadatas=new_meta)
            all_docs = new_docs
            all_ids  = new_ids

    # Build the BM25 index — BM25 needs each document pre-split into individual words
    tokenized_docs = []
    for doc in all_docs:
        words = re.findall(r"[a-zA-Z0-9]+", doc.lower())  # lowercase and strip punctuation first
        tokenized_docs.append(words)

    bm25_index = BM25Okapi(tokenized_docs)

    # Save everything into the cache dict so future calls reuse it without reloading
    _search_state["initialized"] = True
    _search_state["collection"]  = collection
    _search_state["bm25"]        = bm25_index
    _search_state["corpus_docs"] = all_docs
    _search_state["corpus_ids"]  = all_ids
    _search_state["embed_model"] = embed_model

    return True, ""


def _combine_rankings_with_rrf(rankings, k=60):
    """Merge multiple ranked lists into one using Reciprocal Rank Fusion (RRF).

    RRF formula: score(doc) += 1 / (k + rank)
    A document that appears near the top in BOTH lists gets a much higher score
    than one that only appears near the top in one list. k=60 is the standard constant."""
    scores = {}  # maps doc_id → combined RRF score

    for ranked_list in rankings:
        for position, doc_id in enumerate(ranked_list):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] = scores[doc_id] + 1.0 / (k + position + 1)

    score_pairs  = list(scores.items())
    sorted_pairs = sorted(score_pairs, key=lambda pair: pair[1], reverse=True)
    return sorted_pairs


@tool
def search_documents(query: str, top_k: int = 5) -> str:
    """
    Search the travel city-guide corpus using hybrid RAG
    (semantic search + BM25 keyword search, combined with Reciprocal Rank Fusion).

    Use this tool for ANY question about travel destinations — sights, food,
    transport, accommodation, visa rules, seasons, local customs, budgeting,
    or any destination-specific topic. Always prefer this over guessing.

    Args:
        query: Natural-language search query describing what you need to find.
        top_k: Number of result passages to return (default 5, max 8).
    """
    # Make sure ChromaDB and BM25 are loaded (first call takes ~2 seconds)
    success, error_message = _init_search()
    if not success:
        return "ERROR: " + error_message

    # Pull the cached components out of the shared dict
    collection  = _search_state["collection"]
    bm25_index  = _search_state["bm25"]
    corpus_docs = _search_state["corpus_docs"]
    corpus_ids  = _search_state["corpus_ids"]
    embed_model = _search_state["embed_model"]

    # Clamp top_k to a reasonable range
    if top_k < 5:
        top_k = 5
    if top_k > 8:
        top_k = 8

    # Retrieve a larger candidate pool first, then narrow it down to top_k using RRF.
    # This gives both search methods more room to surface relevant results.
    pool_size = min(20, len(corpus_docs))

    # Step 1: Semantic search
    # Convert the query into an embedding vector, then ask ChromaDB to find
    # chunks whose embedding vectors are closest (= most similar in meaning).
    query_embedding  = embed_model.encode(query).tolist()
    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=pool_size,
        include=["documents", "metadatas"],
    )
    semantic_ranked_ids = semantic_results["ids"][0]  # [0] because only one query was sent

    # Step 2: BM25 keyword search
    # BM25 scores each chunk by how often the query's rare words appear in it.
    # This catches exact keyword matches that semantic search might miss.
    query_tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    bm25_scores  = bm25_index.get_scores(query_tokens)

    # Sort all chunk positions by their BM25 score, highest first
    all_positions    = list(range(len(corpus_ids)))
    sorted_positions = sorted(all_positions, key=lambda pos: bm25_scores[pos], reverse=True)
    bm25_ranked_ids  = [corpus_ids[pos] for pos in sorted_positions[:pool_size]]

    # Step 3: Merge both rankings with RRF
    # Chunks that rank highly in BOTH semantic and BM25 results float to the top.
    fused_results = _combine_rankings_with_rrf([semantic_ranked_ids, bm25_ranked_ids])
    top_ids       = [doc_id for doc_id, score in fused_results[:top_k]]

    # Step 4: Fetch the text for each top result and format it
    id_to_doc = {corpus_ids[i]: corpus_docs[i] for i in range(len(corpus_ids))}

    # 800 chars is enough to hold a full ~512-char chunk without truncating it
    MAX_CHUNK_CHARS = 800

    formatted_results = []
    for doc_id in top_ids:
        if doc_id not in id_to_doc:
            continue

        chunk_text = id_to_doc[doc_id][:MAX_CHUNK_CHARS]
        if len(id_to_doc[doc_id]) > MAX_CHUNK_CHARS:
            chunk_text = chunk_text.rstrip() + "..."

        # Convert the ID back to a readable city name: "new_york_4" → "New York"
        parts     = doc_id.rsplit("_", 1)
        city_raw  = parts[0]
        city_name = city_raw.replace("_", " ").title()

        formatted_results.append("[Source: " + city_name + "]\n" + chunk_text)

    if not formatted_results:
        return "No relevant information found in the city guides for this query."

    # Join all results with a visible separator so the agent can read each one clearly
    return "\n\n---\n\n".join(formatted_results)


# Export ALL_TOOLS — import this list wherever the agent needs access to all four tools
ALL_TOOLS = [calculator, get_weather, read_file, search_documents]

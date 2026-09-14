# tools.py — The four tools the agent can call.
#
# 1. calculator       — safe maths evaluation
# 2. get_weather      — live weather via Open-Meteo (no API key needed)
# 3. read_file        — read a local text file
# 4. search_documents — hybrid semantic + keyword search over the city guides
#
# Run day3_rag_pipeline.py at least once before using search_documents.

import json
import math
import os
import re
import urllib.request
import urllib.parse

from langchain_core.tools import tool  # @tool decorator turns a function into an agent tool


# ---------------------------------------------------------------------------
# Tool 1: Calculator
# ---------------------------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Supports +, -, *, /, **, sqrt, sin, cos, log, abs, round.
    Example: expression='2**10 + sqrt(144)'
    """
    # Build a dict of every safe math function (sin, cos, sqrt, log, etc.)
    # so the expression can use them, but nothing else dangerous.
    # dir(math) returns all the names in the math module.
    safe_names = {}
    for name in dir(math):
        # Skip private/internal names that start with underscore
        if not name.startswith("_"):
            safe_names[name] = getattr(math, name)

    # Also add abs() and round() which live outside the math module
    safe_names["abs"] = abs
    safe_names["round"] = round

    try:
        # eval() runs the expression string as code.
        # Passing {} as __builtins__ strips out all built-in functions so eval
        # cannot do anything dangerous like open files or import modules.
        result = eval(expression, {"__builtins__": {}}, safe_names)  # noqa: S307
        return str(result)
    except Exception as error:
        return "ERROR: " + str(error)


# ---------------------------------------------------------------------------
# Tool 2: Weather
# ---------------------------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """
    Fetch the current weather for a city using the Open-Meteo API (no API key needed).
    Returns current temperature in Celsius and wind speed in km/h.
    Example: city='Tokyo'
    """
    try:
        # Step 1: convert the city name into GPS coordinates (latitude and longitude).
        # urlencode() turns the dict into a URL query string: ?name=Tokyo&count=1&...
        geo_params = urllib.parse.urlencode(
            {"name": city, "count": 1, "language": "en", "format": "json"}
        )

        # Open the URL and read the response
        geocoding_url = "https://geocoding-api.open-meteo.com/v1/search?" + geo_params
        with urllib.request.urlopen(geocoding_url, timeout=8) as response:
            raw_bytes = response.read()               # read() returns raw bytes
            data = json.loads(raw_bytes)              # json.loads() turns bytes into a Python dict

        # The API returns a list of matching places; use the first (best) one
        geo_results = data.get("results", [])         # .get() returns [] if the key is missing
        if not geo_results:
            return "ERROR: City '" + city + "' not found."

        location  = geo_results[0]
        lat       = location["latitude"]
        lon       = location["longitude"]
        city_name = location["name"]

        # country might not always be present, so use "" as fallback
        if "country" in location:
            country = location["country"]
        else:
            country = ""

        # Step 2: fetch the actual weather for those coordinates
        weather_params = urllib.parse.urlencode({
            "latitude":      lat,
            "longitude":     lon,
            "current":       "temperature_2m,wind_speed_10m",  # which values to return
            "forecast_days": 1,
        })

        weather_url = "https://api.open-meteo.com/v1/forecast?" + weather_params
        with urllib.request.urlopen(weather_url, timeout=8) as response:
            raw_bytes = response.read()
            weather_data = json.loads(raw_bytes)

        # "current" holds the live temperature and wind speed readings
        current = weather_data["current"]
        temperature = current["temperature_2m"]
        wind_speed  = current["wind_speed_10m"]

        return city_name + ", " + country + " — temp: " + str(temperature) + "°C, wind: " + str(wind_speed) + " km/h"

    except Exception as error:
        return "ERROR: " + str(error)


# ---------------------------------------------------------------------------
# Tool 3: Read file
# ---------------------------------------------------------------------------

@tool
def read_file(path: str) -> str:
    """
    Read a local text file (max 4 KB) and return its contents.
    Path must be relative to the week2/ working directory.
    Path traversal (using '..' or absolute paths) is blocked.
    Example: path='data/city_guides/paris.txt'
    """
    # os.path.normpath() cleans up the path (removes double slashes, resolves ..)
    safe_path = os.path.normpath(path)

    # Block attempts to escape the working directory (e.g. ../../passwords.txt)
    if os.path.isabs(safe_path):
        return "ERROR: Path traversal denied."
    if safe_path.startswith(".."):
        return "ERROR: Path traversal denied."

    try:
        with open(safe_path, encoding="utf-8") as file:
            content = file.read(4096)  # read at most 4 KB to avoid huge files

        if content:
            return content
        else:
            return "(empty file)"

    except FileNotFoundError:
        return "ERROR: File not found — " + path
    except Exception as error:
        return "ERROR: " + str(error)


# ---------------------------------------------------------------------------
# Tool 4: Document search (hybrid semantic + keyword)
#
# We use a "lazy singleton" pattern: the embedding model and BM25 index are
# only loaded the FIRST time search_documents is called (~2 seconds startup).
# After that, they stay in memory and every search reuses them instantly.
# ---------------------------------------------------------------------------

# This dict stores the search components once they are loaded.
# "initialized": False means nothing has been loaded yet.
_search_state = {
    "initialized": False,
    "collection":  None,   # the ChromaDB collection (vector database)
    "bm25":        None,   # the BM25 keyword index
    "corpus_docs": [],     # list of every chunk's text
    "corpus_ids":  [],     # list of every chunk's ID (e.g. "paris_3")
    "embed_model": None,   # the sentence embedding model
}


def _init_search():
    """Load ChromaDB and BM25 on the very first call.
    Returns True and an empty string on success.
    Returns False and an error message on failure."""

    # If already loaded from a previous call, skip everything
    if _search_state["initialized"]:
        return True, ""

    # Try importing optional libraries — they might not be installed
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        from rank_bm25 import BM25Okapi
    except ImportError as error:
        return False, "Missing dependency: " + str(error) + ". Run: pip install -r requirements.txt"

    # __file__ is the path to this tools.py file.
    # We build the path to the db/chroma folder that day3_rag_pipeline.py created.
    this_folder = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(this_folder, "db", "chroma")

    if not os.path.exists(db_path):
        return False, "ChromaDB not found. Run day3_rag_pipeline.py first to build the index."

    try:
        # Connect to the ChromaDB database on disk
        client = chromadb.PersistentClient(path=db_path)
        # Get the collection that day3_rag_pipeline.py created
        collection = client.get_collection("city_guides")
    except Exception:
        return False, "City guides collection not found. Run day3_rag_pipeline.py first."

    if collection.count() == 0:
        return False, "Collection is empty. Run day3_rag_pipeline.py first."

    # Load every document from ChromaDB so we can build the BM25 keyword index
    all_data = collection.get(include=["documents", "metadatas"])
    all_docs = all_data["documents"]   # list of text strings
    all_ids  = all_data["ids"]         # list of ID strings like "paris_3"

    # Load the sentence embedding model (converts text to numbers for semantic search).
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    # Check if city guide files have updates not yet reflected in ChromaDB
    guides_dir = os.path.join(this_folder, "data", "city_guides")
    if os.path.exists(guides_dir):
        needs_sync = not any("Eiffel Tower (iconic 330 m" in d for d in all_docs) or not any("Khatkhate" in d for d in all_docs)
        if needs_sync:
            # Re-sync collection with files on disk
            try:
                client.delete_collection("city_guides")
            except Exception:
                pass
            collection = client.create_collection("city_guides")

            def _chunk_text(text, chunk_size=512, overlap=64):
                chunks = []
                start = 0
                while start < len(text):
                    end = start + chunk_size
                    chunk = text[start:end]
                    if end < len(text):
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

            new_embs = embed_model.encode(new_docs, show_progress_bar=False, batch_size=32).tolist()
            collection.add(documents=new_docs, embeddings=new_embs, ids=new_ids, metadatas=new_meta)
            all_docs = new_docs
            all_ids = new_ids

    # BM25 needs each document split into individual words
    tokenized_docs = []
    for doc in all_docs:
        words = re.findall(r"[a-zA-Z0-9]+", doc.lower())  # strip punctuation first
        tokenized_docs.append(words)

    bm25_index = BM25Okapi(tokenized_docs)

    # Save everything into the shared dict so future calls can reuse them
    _search_state["initialized"] = True
    _search_state["collection"]  = collection
    _search_state["bm25"]        = bm25_index
    _search_state["corpus_docs"] = all_docs
    _search_state["corpus_ids"]  = all_ids
    _search_state["embed_model"] = embed_model

    return True, ""


def _get_rrf_score(index, bm25_scores):
    """Helper function used for sorting by BM25 score.
    sorted() needs a function that takes one argument and returns the sort key."""
    return bm25_scores[index]


def _combine_rankings_with_rrf(rankings, k=60):
    """Merge multiple ranked lists into one using Reciprocal Rank Fusion (RRF)."""
    scores = {}   # will map doc_id -> total RRF score

    for ranked_list in rankings:
        for position, doc_id in enumerate(ranked_list):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] = scores[doc_id] + 1.0 / (k + position + 1)

    score_pairs = list(scores.items())

    def get_score(pair):
        return pair[1]

    sorted_pairs = sorted(score_pairs, key=get_score, reverse=True)
    return sorted_pairs


@tool
def search_documents(query: str, top_k: int = 5) -> str:
    """
    Search the travel city-guide corpus using hybrid semantic + keyword retrieval.

    Use this tool for ANY question about travel destinations — sights, food,
    transport, accommodation, visa rules, seasons, local customs, budgeting,
    or any destination-specific topic. Always prefer this over guessing.

    Args:
        query: Natural-language search query describing what you need to find.
        top_k: Number of result passages to return (default 5, max 8).
    """
    # Make sure the search components are loaded (first call takes ~2 seconds)
    success, error_message = _init_search()
    if not success:
        return "ERROR: " + error_message

    # Pull the loaded components out of the shared dict
    collection  = _search_state["collection"]
    bm25_index  = _search_state["bm25"]
    corpus_docs = _search_state["corpus_docs"]
    corpus_ids  = _search_state["corpus_ids"]
    embed_model = _search_state["embed_model"]

    # Ensure top_k is within 5 to 8
    if top_k < 5:
        top_k = 5
    if top_k > 8:
        top_k = 8

    # We retrieve a larger "pool" of candidates first, then narrow down to top_k.
    pool_size = min(20, len(corpus_docs))

    # --- Step A: Semantic search — find chunks most similar in MEANING ---
    query_embedding = embed_model.encode(query).tolist()

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=pool_size,
        include=["documents", "metadatas"],
    )
    semantic_ranked_ids = semantic_results["ids"][0]

    # --- Step B: Keyword search (BM25) ---
    query_tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    bm25_scores = bm25_index.get_scores(query_tokens)

    all_positions = list(range(len(corpus_ids)))

    def get_bm25_score(position):
        return bm25_scores[position]

    sorted_positions = sorted(all_positions, key=get_bm25_score, reverse=True)
    best_positions = sorted_positions[:pool_size]
    bm25_ranked_ids = [corpus_ids[position] for position in best_positions]

    # --- Step C: Combine both rankings using Reciprocal Rank Fusion ---
    fused_results = _combine_rankings_with_rrf([semantic_ranked_ids, bm25_ranked_ids])

    top_ids = [doc_id for doc_id, score in fused_results[:top_k]]

    # --- Step D: Fetch the text for each top result and format it ---
    id_to_doc = {corpus_ids[i]: corpus_docs[i] for i in range(len(corpus_ids))}

    # Increase chunk char limit to 800 so full chunks (typically ~512 chars) fit without truncation
    MAX_CHUNK_CHARS = 800

    formatted_results = []
    for doc_id in top_ids:
        if doc_id not in id_to_doc:
            continue

        chunk_text = id_to_doc[doc_id][:MAX_CHUNK_CHARS]
        if len(id_to_doc[doc_id]) > MAX_CHUNK_CHARS:
            chunk_text = chunk_text.rstrip() + "..."

        parts     = doc_id.rsplit("_", 1)
        city_raw  = parts[0]
        city_name = city_raw.replace("_", " ").title()

        formatted_results.append("[Source: " + city_name + "]\n" + chunk_text)

    if not formatted_results:
        return "No relevant information found in the city guides for this query."

    # Join all results with a visible separator between them
    return "\n\n---\n\n".join(formatted_results)


# Import ALL_TOOLS wherever you need to give the agent access to all four tools.
ALL_TOOLS = [calculator, get_weather, read_file, search_documents]

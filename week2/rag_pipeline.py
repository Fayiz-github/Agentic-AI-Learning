"""
rag_pipeline.py — Build the RAG (Retrieval-Augmented Generation) pipeline.

Steps:
  1. Load all 5 city-guide .txt files from data/city_guides/
  2. Split each file into overlapping chunks (512 chars with 64-char overlap)
  3. Embed the chunks using sentence-transformers/all-MiniLM-L6-v2 (local model, ~80 MB)
  4. Store embeddings + text in ChromaDB (saved to disk automatically)
  5. Run 10 test queries comparing semantic-only vs. hybrid search

Run this ONCE before running agent.py or retrieval_tool.py.

Run:
    python rag_pipeline.py
"""

import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Settings — change these to experiment with different configurations
# ---------------------------------------------------------------------------
GUIDES_DIR    = Path("data/city_guides")  # folder containing the .txt city guide files
DB_PATH       = "db/chroma"              # where ChromaDB saves its data to disk
COLLECTION    = "city_guides"            # name of our ChromaDB collection
CHUNK_SIZE    = 512                      # characters per chunk (~100 words)
CHUNK_OVERLAP = 64                       # characters of overlap between consecutive chunks
EMBED_MODEL   = "all-MiniLM-L6-v2"      # embedding model downloaded from HuggingFace

os.makedirs("db", exist_ok=True)   # make sure the db/ folder exists
DIVIDER = "=" * 60


# ---------------------------------------------------------------------------
# Step 1: Load the city guide documents from disk
# ---------------------------------------------------------------------------
print("\n" + DIVIDER)
print("STEP 1 — Loading city guide documents")
print(DIVIDER)

# documents will hold city name -> full text, e.g. {"paris": "Paris is...", ...}
documents = {}

# GUIDES_DIR.glob("*.txt") finds all .txt files in the folder
# sorted() makes the order consistent across different operating systems
for file_path in sorted(GUIDES_DIR.glob("*.txt")):
    city_name = file_path.stem              # .stem removes ".txt" — gives just "paris"
    text = file_path.read_text(encoding="utf-8")   # read the whole file as a string
    documents[city_name] = text

    # Count the number of lines: count newline characters and add 1
    num_lines = text.count("\n") + 1
    print("  " + city_name + "  " + str(len(text)) + " chars  " + str(num_lines) + " lines")

print("\n  Total: " + str(len(documents)) + " documents loaded")


# ---------------------------------------------------------------------------
# Step 2: Split each document into smaller chunks
#
# Why chunk? We want to retrieve only the relevant section, not the whole file.
# Why overlap? If a sentence falls on a boundary, it will be incomplete in both
# chunks. A 64-char overlap ensures every sentence appears whole in at least one chunk.
# ---------------------------------------------------------------------------
print("\n" + DIVIDER)
print("STEP 2 — Chunking documents")
print(DIVIDER)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split a long text into overlapping chunks, breaking at sentence ends where possible."""
    chunks = []
    start  = 0   # index where the current chunk starts

    while start < len(text):
        end   = start + chunk_size   # where this chunk ends (tentatively)
        chunk = text[start:end]      # grab the slice of text

        # If we are NOT at the very end of the document, look for a better break point
        # so we don't cut a sentence in the middle
        if end < len(text):
            # rfind() searches BACKWARDS and returns the index of the pattern,
            # or -1 if not found. We try several natural sentence-ending patterns.
            break_at_period_newline  = chunk.rfind(".\n")
            break_at_period_space    = chunk.rfind(". ")
            break_at_blank_line      = chunk.rfind("\n\n")
            break_at_newline         = chunk.rfind("\n")
            break_at_question        = chunk.rfind("? ")
            break_at_exclamation     = chunk.rfind("! ")

            # Pick the latest break point found (the one closest to the end of the chunk)
            best_break = max(
                break_at_period_newline,
                break_at_period_space,
                break_at_blank_line,
                break_at_newline,
                break_at_question,
                break_at_exclamation,
            )

            # Only use this break if it's past the first third of the chunk.
            # A break near the start would make the chunk too short.
            if best_break > chunk_size // 3:
                chunk = chunk[:best_break + 1]   # trim the chunk to end at the break point

        chunk = chunk.strip()   # remove leading/trailing whitespace

        # Ignore tiny leftover fragments (less than 40 chars is useless for search)
        if len(chunk) > 40:
            chunks.append(chunk)

        # Move the start forward by the chunk length MINUS the overlap,
        # so the next chunk begins slightly before this one ended.
        # Guard: always advance by at least 1 to prevent an infinite loop
        # when the remaining tail is exactly `overlap` characters long
        # (len(chunk) - overlap == 0 in that edge case).
        advance = len(chunk) - overlap
        start = start + max(advance, chunk_size // 2)  # min advance = half chunk, prevents duplicate micro-chunks

    return chunks


# Build the master list of all chunks across all documents
all_chunks = []

for city_name, text in documents.items():
    city_chunks = chunk_text(text)

    # Give each chunk a unique ID and store useful metadata with it
    chunk_index = 0
    for chunk in city_chunks:
        all_chunks.append({
            "id":       city_name + "_" + str(chunk_index),   # e.g. "paris_3"
            "text":     chunk,
            "metadata": {"city": city_name, "chunk_index": chunk_index},
        })
        chunk_index = chunk_index + 1

    print("  " + city_name + " -> " + str(len(city_chunks)) + " chunks")

print("\n  Total: " + str(len(all_chunks)) + " chunks across all documents")


# ---------------------------------------------------------------------------
# Step 3: Embed the chunks (convert text into numbers)
#
# Embedding = turning text into a list of numbers (a "vector") that captures
# its meaning. Two chunks with similar meaning will have similar vectors.
# That similarity is how semantic search finds relevant results.
#
# The model produces 384 numbers per chunk and runs fast on CPU.
# It is downloaded once to the HuggingFace cache on the first run (~80 MB).
# ---------------------------------------------------------------------------
print("\n" + DIVIDER)
print("STEP 3 — Embedding with " + EMBED_MODEL)
print(DIVIDER)
print("  (First run downloads ~80 MB model to HuggingFace cache — be patient)")

# Load the embedding model (downloads on first run, then cached for later runs)
embed_model = SentenceTransformer(EMBED_MODEL)

# Pull the text out of each chunk dict so we can encode them all at once
chunk_texts = []
for chunk in all_chunks:
    chunk_texts.append(chunk["text"])

# encode() converts every text string into a vector (list of numbers).
# batch_size=32 means it processes 32 chunks at a time for efficiency.
embeddings = embed_model.encode(chunk_texts, show_progress_bar=True, batch_size=32)

print("\n  Generated " + str(len(embeddings)) + " embeddings (dim=" + str(embeddings.shape[1]) + ")")


# ---------------------------------------------------------------------------
# Step 4: Store chunks + embeddings in ChromaDB (vector database)
#
# ChromaDB is a database that lets us search by meaning later.
# PersistentClient saves everything to disk automatically.
# We delete and recreate the collection each time so re-running this script
# always produces a clean, fresh index.
# ---------------------------------------------------------------------------
print("\n" + DIVIDER)
print("STEP 4 — Storing in ChromaDB")
print(DIVIDER)

# Connect to (or create) the ChromaDB database folder on disk
chroma_client = chromadb.PersistentClient(path=DB_PATH)

# Delete the old collection if it exists so we start fresh
try:
    chroma_client.delete_collection(COLLECTION)
    print("  Deleted existing collection (fresh rebuild)")
except Exception:
    pass   # if it didn't exist yet, that's fine — just continue

# Create a new collection.
# "hnsw:space": "cosine" tells ChromaDB to use cosine similarity for comparisons.
collection = chroma_client.create_collection(
    name=COLLECTION,
    metadata={"hnsw:space": "cosine"},
)

# Prepare the four lists that ChromaDB needs
ids_list        = []
documents_list  = []
metadatas_list  = []
embeddings_list = []

for i in range(len(all_chunks)):
    ids_list.append(all_chunks[i]["id"])
    documents_list.append(all_chunks[i]["text"])
    metadatas_list.append(all_chunks[i]["metadata"])
    # .tolist() converts a numpy array into a plain Python list
    embeddings_list.append(embeddings[i].tolist())

# Add everything to the collection in one batch
collection.add(
    ids=ids_list,
    documents=documents_list,
    metadatas=metadatas_list,
    embeddings=embeddings_list,
)
print("  Stored " + str(collection.count()) + " chunks at '" + DB_PATH + "'")


# ---------------------------------------------------------------------------
# Step 5: Test — semantic search vs. hybrid search on 10 sample queries
#
# Semantic search: converts the query to a vector and finds chunks whose
#   vectors are closest (most similar in meaning).
#
# BM25 keyword search: scores chunks based on how often rare query words
#   appear in them (classic search-engine style).
#
# Hybrid: runs both, then merges the rankings with Reciprocal Rank Fusion.
#   RRF score = 1/(k + rank) added up across all lists.
#   Documents that score well in BOTH methods float to the top.
# ---------------------------------------------------------------------------
print("\n" + DIVIDER)
print("STEP 5 — Comparing semantic vs. hybrid search on 10 queries")
print(DIVIDER)

# Prepare the BM25 keyword index — needs each document split into words
tokenized_corpus = []
for chunk in all_chunks:
    words = chunk["text"].lower().split()
    tokenized_corpus.append(words)

bm25_index = BM25Okapi(tokenized_corpus)

# Quick lookup structures
chunk_ids   = []
for chunk in all_chunks:
    chunk_ids.append(chunk["id"])

id_to_chunk = {}
for chunk in all_chunks:
    id_to_chunk[chunk["id"]] = chunk


def semantic_search(query, top_k=3):
    """Find the top_k chunks most similar in meaning to the query."""
    # Convert the query to a vector, then ask ChromaDB for the closest chunks
    query_embedding = embed_model.encode(query).tolist()
    search_results  = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # ChromaDB returns lists-of-lists; [0] gets our single query's results
    # distance is cosine DISTANCE (0=identical); score = 1 - distance
    results = []
    num_results = len(search_results["ids"][0])
    for i in range(num_results):
        city  = search_results["metadatas"][0][i]["city"]
        score = round(1 - search_results["distances"][0][i], 3)
        text  = search_results["documents"][0][i][:100]
        results.append({"city": city, "score": score, "text": text})

    return results


def hybrid_search(query, top_k=3):
    """Combine semantic and keyword search using Reciprocal Rank Fusion (RRF)."""

    # Retrieve a larger candidate pool so both methods have room to work
    pool_size = min(20, len(chunk_ids))

    # --- Semantic ranking ---
    query_embedding  = embed_model.encode(query).tolist()
    semantic_results = collection.query(query_embeddings=[query_embedding], n_results=pool_size)
    semantic_ranked_ids = semantic_results["ids"][0]

    # --- BM25 keyword ranking ---
    # Split the query into words and get a relevance score for every chunk
    query_words = query.lower().split()
    bm25_scores = bm25_index.get_scores(query_words)

    # Sort all chunk positions by their BM25 score (highest first)
    all_positions = list(range(len(chunk_ids)))

    def get_score_for_position(pos):
        return bm25_scores[pos]

    sorted_positions = sorted(all_positions, key=get_score_for_position, reverse=True)

    # Keep only the top pool_size positions, then convert to chunk IDs
    bm25_ranked_ids = []
    for pos in sorted_positions[:pool_size]:
        bm25_ranked_ids.append(chunk_ids[pos])

    # --- Merge both rankings with RRF ---
    k         = 60   # standard RRF constant
    rrf_scores = {}  # will hold chunk_id -> combined score

    for rank, doc_id in enumerate(semantic_ranked_ids):
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = 0.0
        rrf_scores[doc_id] = rrf_scores[doc_id] + 1.0 / (k + rank + 1)

    for rank, doc_id in enumerate(bm25_ranked_ids):
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = 0.0
        rrf_scores[doc_id] = rrf_scores[doc_id] + 1.0 / (k + rank + 1)

    # Sort all doc IDs by their combined RRF score, highest first
    def get_rrf_score(doc_id):
        return rrf_scores[doc_id]

    all_doc_ids   = list(rrf_scores.keys())
    sorted_doc_ids = sorted(all_doc_ids, key=get_rrf_score, reverse=True)
    top_ids        = sorted_doc_ids[:top_k]

    # Build the result list
    results = []
    for doc_id in top_ids:
        if doc_id not in id_to_chunk:
            continue   # safety check in case of any ID mismatch
        city  = id_to_chunk[doc_id]["metadata"]["city"]
        score = round(rrf_scores[doc_id], 4)
        text  = id_to_chunk[doc_id]["text"][:100]
        results.append({"city": city, "score": score, "text": text})

    return results


TEST_QUERIES = [
    "What beaches in Goa are best for swimming?",
    "How do I use public transport in Tokyo?",
    "What street food should I try in Mumbai?",
    "When is the best time of year to visit Goa?",
    "How do I get to the Eiffel Tower by metro?",
    "Where can I find sushi near Tsukiji in Tokyo?",
    "What are the visa requirements for France?",
    "What can I do for free in New York?",
    "What happens during Mumbai monsoon season?",
    "What is the nightlife scene in Goa?",
]

for query in TEST_QUERIES:
    semantic_top = semantic_search(query, 1)
    hybrid_top   = hybrid_search(query, 1)

    # Safely get the top result from each method (the list might be empty)
    if semantic_top:
        semantic_city  = semantic_top[0]["city"]
        semantic_score = semantic_top[0]["score"]
        semantic_text  = semantic_top[0]["text"]
    else:
        semantic_city  = "?"
        semantic_score = 0
        semantic_text  = ""

    if hybrid_top:
        hybrid_city  = hybrid_top[0]["city"]
        hybrid_score = hybrid_top[0]["score"]
        hybrid_text  = hybrid_top[0]["text"]
    else:
        hybrid_city  = "?"
        hybrid_score = 0
        hybrid_text  = ""

    # Did both methods pick the same city as the top result?
    if semantic_city == hybrid_city:
        agreement = "both methods agree"
    else:
        agreement = "methods differ"

    print("\n  Q: " + query)
    print("     Semantic -> [" + semantic_city + "] (score=" + str(semantic_score) + ") " + semantic_text[:60] + "...")
    print("     Hybrid   -> [" + hybrid_city + "] (score=" + str(hybrid_score) + ") " + hybrid_text[:60] + "...")
    print("     " + agreement)

print("\n[Day 3 complete]")
print("  ChromaDB index saved to '" + DB_PATH + "'")
print("  Run agent.py to use the full agent with search_documents.")

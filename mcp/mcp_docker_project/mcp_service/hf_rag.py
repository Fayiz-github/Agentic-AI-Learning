"""
Hugging Face Semantic RAG (Retrieval-Augmented Generation) Engine
=================================================================
This module provides dense vector search over private company policies.

How It Works (In Plain English):
--------------------------------
1. Text Embeddings:
   We use the open-source 'sentence-transformers/all-MiniLM-L6-v2' model.
   It converts English text into a 384-dimensional list of numbers (a vector).
   Sentences with similar meanings will have vectors pointing in similar directions.

2. Document Indexing:
   At startup, we embed all internal knowledge base policies and normalize them
   to unit length (L2 norm = 1.0).

3. Semantic Search (Cosine Similarity):
   When a user asks a question (e.g., "What perks do platinum members get?"):
   - We convert the question into a vector.
   - We calculate the dot product between the question vector and each document vector.
     Because vectors are normalized, the dot product equals Cosine Similarity (range -1 to 1).
   - Higher score = closer semantic match!
   - We return the top-K matching policies.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Load the Hugging Face embedding model (runs completely offline and fast on CPU)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# In-memory store of corporate knowledge documents
KNOWLEDGE_DOCS = [
    {
        "id": "KB-01",
        "topic": "Return Policy",
        "text": "Customers can return unused items within 30 days of delivery for a full refund."
    },
    {
        "id": "KB-02",
        "topic": "VIP Perks",
        "text": "Platinum tier customers receive free next-day express shipping and 5% store cashback."
    },
    {
        "id": "KB-03",
        "topic": "Order Cancellation",
        "text": "Orders can only be cancelled while status is 'Processing'. Shipped orders cannot be cancelled."
    },
    {
        "id": "KB-04",
        "topic": "International Shipments",
        "text": "We ship to over 50 countries. Customs duty is prepaid at checkout."
    },
]

# Pre-compute document embeddings once at startup so searches are instantaneous
doc_texts = [d["text"] for d in KNOWLEDGE_DOCS]
doc_embeddings = model.encode(doc_texts, normalize_embeddings=True)


def semantic_rag_search(query: str, top_k: int = 2) -> list[dict]:
    """
    Perform dense vector semantic retrieval over the knowledge base.

    Args:
        query (str): The search query (e.g., "How to return an item?").
        top_k (int): Number of most relevant documents to return.

    Returns:
        list[dict]: Ranked list of matching documents with similarity scores.
    """
    # Step 1: Convert query into a normalized embedding vector
    query_vec = model.encode([query], normalize_embeddings=True)[0]

    # Step 2: Compute cosine similarity via dot product (since vectors are L2-normalized)
    scores = np.dot(doc_embeddings, query_vec)

    # Step 3: Sort indices by descending score and take the top_k
    top_indices = np.argsort(scores)[::-1][:top_k]

    # Step 4: Format results into structured dictionaries
    results = []
    for idx in top_indices:
        results.append({
            "doc_id": KNOWLEDGE_DOCS[idx]["id"],
            "topic": KNOWLEDGE_DOCS[idx]["topic"],
            "similarity": round(float(scores[idx]), 4),
            "content": KNOWLEDGE_DOCS[idx]["text"]
        })

    return results

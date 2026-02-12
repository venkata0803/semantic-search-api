from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import time
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import json

app = FastAPI()

# ----------------------------
# Load Models
# ----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ----------------------------
# Load Documents (67 docs)
# ----------------------------
with open("documents.json", "r") as f:
    documents = json.load(f)

doc_texts = [doc["content"] for doc in documents]

# Compute embeddings
doc_embeddings = embed_model.encode(doc_texts)
doc_embeddings = np.array(doc_embeddings).astype("float32")

# Create FAISS index
index = faiss.IndexFlatIP(doc_embeddings.shape[1])
faiss.normalize_L2(doc_embeddings)
index.add(doc_embeddings)

# ----------------------------
# Request Schema
# ----------------------------
class SearchRequest(BaseModel):
    query: str
    k: int = 12
    rerank: bool = True
    rerankK: int = 7

# ----------------------------
# Search Endpoint
# ----------------------------
@app.post("/search")
def search(req: SearchRequest):
    start = time.time()

    query_embedding = embed_model.encode([req.query]).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, req.k)

    candidates = []
    for idx, score in zip(indices[0], scores[0]):
        candidates.append({
            "id": documents[idx]["id"],
            "score": float(score),
            "content": documents[idx]["content"],
            "metadata": {"source": documents[idx].get("source", "")}
        })

    reranked = False

    if req.rerank:
        reranked = True
        pairs = [(req.query, c["content"]) for c in candidates]
        rerank_scores = rerank_model.predict(pairs)

        # Normalize 0-1
        min_s = min(rerank_scores)
        max_s = max(rerank_scores)

        normalized = [
            (s - min_s) / (max_s - min_s + 1e-9)
            for s in rerank_scores
        ]

        for i in range(len(candidates)):
            candidates[i]["score"] = float(normalized[i])

        candidates = sorted(
            candidates,
            key=lambda x: x["score"],
            reverse=True
        )[:req.rerankK]

    latency = int((time.time() - start) * 1000)

    return {
        "results": candidates,
        "reranked": reranked,
        "metrics": {
            "latency": latency,
            "totalDocs": len(documents)
        }
    }

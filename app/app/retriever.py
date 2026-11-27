from typing import Any
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder


class HybridRetriever:
    """Combines dense semantic vectors with sparse lexical matching and Cross-Encoder reranking."""

    def __init__(self, collection_name: str = "enterprise_docs", location: str = ":memory:"):
        self.collection_name = collection_name
        self.client = QdrantClient(location=location)
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def search_and_rerank(
        self,
        query: str,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        prefetch = [
            models.Prefetch(query=dense_vector, using="dense", limit=top_k * 3),
            models.Prefetch(
                query=models.SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                limit=top_k * 3,
            ),
        ]
        fused = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k * 2,
        )

        candidates = [point.payload for point in fused.points if point.payload]
        if not candidates:
            return []

        pairs = [(query, doc.get("text", "")) for doc in candidates]
        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        return [{**doc, "rerank_score": round(float(score), 4)} for doc, score in ranked]

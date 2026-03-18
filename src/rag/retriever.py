"""
src/rag/retriever.py
RailGuard AI — RAG Retrieval Module

Wraps ChromaDB + SentenceTransformers for document retrieval.
"""

from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer


class RailGuardRetriever:
    """Query ChromaDB for maintenance documents by semantic similarity."""

    def __init__(
        self,
        chroma_dir: str,
        collection_name: str,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_k: int = 5,
        score_threshold: float = 0.50,
    ):
        self.embed_model = SentenceTransformer(embed_model_name)
        client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = client.get_collection(collection_name)
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(
        self,
        query: str,
        loco_id: str | None = None,
        doc_types: list[str] | None = None,
    ) -> list[dict]:
        """Return list of matching chunks with metadata and similarity scores."""
        query_embedding = self.embed_model.encode(query).tolist()

        where: dict = {}
        if loco_id and doc_types:
            where = {"$and": [{"loco_id": loco_id}, {"doc_type": {"$in": doc_types}}]}
        elif loco_id:
            where = {"loco_id": loco_id}
        elif doc_types:
            where = {"doc_type": {"$in": doc_types}}

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": self.top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = round(1.0 - float(dist), 4)
            if similarity < self.score_threshold:
                continue
            chunks.append({
                "text": doc,
                "similarity": similarity,
                "loco_id": meta.get("loco_id", ""),
                "doc_type": meta.get("doc_type", ""),
                "doc_id": meta.get("doc_id", ""),
                "date": meta.get("date", ""),
                **{k: v for k, v in meta.items() if k not in
                   ("loco_id", "doc_type", "doc_id", "date", "chunk_index")},
            })

        return sorted(chunks, key=lambda x: x["similarity"], reverse=True)

    def format_for_prompt(self, chunks: list[dict]) -> tuple[str, list[str]]:
        """Format retrieved chunks for LLM prompt injection."""
        if not chunks:
            return "No relevant maintenance documents found.", []

        formatted = []
        citations = []
        for c in chunks:
            citation = (
                f"[{c['doc_type'].upper()} {c['doc_id']} | "
                f"Loco: {c['loco_id']} | Date: {c['date']} | "
                f"Similarity: {c['similarity']}]"
            )
            formatted.append(f"{citation}\n{c['text']}")
            citations.append(citation)

        return "\n\n---\n\n".join(formatted), citations

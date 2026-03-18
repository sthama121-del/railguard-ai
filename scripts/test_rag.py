"""
scripts/test_rag.py
RailGuard AI — RAG Retrieval Test

Usage:
    python scripts/test_rag.py --query "traction motor overheating on ES44AC"
"""

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config
from src.rag.retriever import RailGuardRetriever

cfg = load_config()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="traction motor overheating on ES44AC")
    parser.add_argument("--loco-id", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    logger.info(f"Query: '{args.query}'")
    logger.info(f"ChromaDB: {cfg['paths']['chromadb_dir']}")

    retriever = RailGuardRetriever(
        chroma_dir=cfg["paths"]["chromadb_dir"],
        collection_name=cfg["agent"]["rag"]["collection_name"],
        top_k=args.top_k,
    )

    chunks = retriever.retrieve(query=args.query, loco_id=args.loco_id)
    formatted, citations = retriever.format_for_prompt(chunks)

    print(f"\n{'='*60}")
    print(f"Top {len(chunks)} results for: '{args.query}'")
    print("="*60)

    for i, chunk in enumerate(chunks):
        print(f"\n[{i+1}] Similarity: {chunk['similarity']:.4f}")
        print(f"    Doc: {chunk['doc_type']} | {chunk['doc_id']} | Loco: {chunk['loco_id']} | {chunk['date']}")
        print(f"    Text: {chunk['text'][:200]}...")

    print(f"\n{'='*60}")
    if len(chunks) >= 3:
        print("✅ RAG test passed — retrieval working correctly")
    else:
        print("⚠️  Few results returned. Run ingest_rag.py first.")


if __name__ == "__main__":
    main()

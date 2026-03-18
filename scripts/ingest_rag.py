"""
scripts/ingest_rag.py
RailGuard AI — RAG Document Ingestion Pipeline

Converts maintenance logs, operator notes, inspection reports, and work orders
into text chunks, generates embeddings, and stores in ChromaDB.

Usage:
    python scripts/ingest_rag.py --collection railguard_docs
"""

import argparse
import sys
from pathlib import Path

import chromadb
import duckdb
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config, ensure_dirs

cfg = load_config()
DB_PATH = cfg["etl"]["db_path"]
CHROMA_DIR = cfg["paths"]["chromadb_dir"]
CHUNK_SIZE = cfg["agent"]["rag"]["chunk_size"]
CHUNK_OVERLAP = cfg["agent"]["rag"]["chunk_overlap"]

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_document_corpus(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Extract all unstructured text from DuckDB and format as documents."""
    documents = []

    # Maintenance logs
    maint = con.execute("""
        SELECT log_id, loco_id, date, maintenance_type, technician_id, 
               yard, components_inspected, parts_replaced, notes
        FROM maintenance_logs
        WHERE notes IS NOT NULL AND notes != ''
    """).df()

    for _, row in maint.iterrows():
        text = (
            f"MAINTENANCE LOG {row['log_id']} | Locomotive: {row['loco_id']} | "
            f"Date: {row['date']} | Type: {row['maintenance_type']} | "
            f"Technician: {row['technician_id']} | Yard: {row['yard']}\n"
            f"Components Inspected: {row['components_inspected']}\n"
            f"Parts Replaced: {row['parts_replaced']}\n"
            f"Notes: {row['notes']}"
        )
        documents.append({
            "id": row["log_id"],
            "text": text,
            "doc_type": "maintenance_log",
            "loco_id": row["loco_id"],
            "date": str(row["date"]),
            "technician_id": row["technician_id"],
            "yard": row["yard"],
        })

    logger.info(f"Loaded {len(documents)} maintenance log documents")

    # Work orders
    wo = con.execute("""
        SELECT wo_id, loco_id, open_date, close_date, component,
               work_description, technician_id, root_cause, 
               corrective_action, technician_notes
        FROM work_orders
        WHERE technician_notes IS NOT NULL
    """).df()

    for _, row in wo.iterrows():
        text = (
            f"WORK ORDER {row['wo_id']} | Locomotive: {row['loco_id']} | "
            f"Opened: {row['open_date']} | Closed: {row['close_date']}\n"
            f"Component: {row['component']}\n"
            f"Work Description: {row['work_description']}\n"
            f"Root Cause: {row['root_cause']}\n"
            f"Corrective Action: {row['corrective_action']}\n"
            f"Technician Notes: {row['technician_notes']}"
        )
        documents.append({
            "id": row["wo_id"],
            "text": text,
            "doc_type": "work_order",
            "loco_id": row["loco_id"],
            "date": str(row["open_date"]),
            "component": row["component"],
        })

    logger.info(f"Loaded {len(wo)} work order documents")

    # Inspection reports
    insp = con.execute("""
        SELECT report_id, loco_id, inspection_date, inspector_id,
               yard, inspection_type, overall_condition, defects_found,
               defects_resolved, notes
        FROM inspection_reports
        WHERE notes IS NOT NULL
    """).df()

    for _, row in insp.iterrows():
        text = (
            f"INSPECTION REPORT {row['report_id']} | Locomotive: {row['loco_id']} | "
            f"Date: {row['inspection_date']} | Inspector: {row['inspector_id']}\n"
            f"Type: {row['inspection_type']} | Yard: {row['yard']}\n"
            f"Overall Condition: {row['overall_condition']}\n"
            f"Defects Found: {row['defects_found']}\n"
            f"Defects Resolved: {row['defects_resolved']}\n"
            f"Notes: {row['notes']}"
        )
        documents.append({
            "id": row["report_id"],
            "text": text,
            "doc_type": "inspection_report",
            "loco_id": row["loco_id"],
            "date": str(row["inspection_date"]),
            "inspector_id": row["inspector_id"],
        })

    # Operator notes
    op = con.execute("""
        SELECT note_id, loco_id, date, operator_id, route, 
               note, severity_flag
        FROM operator_notes
        WHERE note IS NOT NULL
    """).df()

    for _, row in op.iterrows():
        text = (
            f"OPERATOR NOTE {row['note_id']} | Locomotive: {row['loco_id']} | "
            f"Date: {row['date']} | Operator: {row['operator_id']} | "
            f"Route: {row['route']} | Severity: {row['severity_flag']}\n"
            f"Note: {row['note']}"
        )
        documents.append({
            "id": row["note_id"],
            "text": text,
            "doc_type": "operator_note",
            "loco_id": row["loco_id"],
            "date": str(row["date"]),
            "route": row["route"],
            "severity_flag": row["severity_flag"],
        })

    logger.info(f"Total documents prepared: {len(documents):,}")
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split long documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = []
    for doc in documents:
        text_chunks = splitter.split_text(doc["text"])
        for i, chunk_text in enumerate(text_chunks):
            chunk = {
                "chunk_id": f"{doc['id']}_chunk_{i}",
                "text": chunk_text,
                **{k: v for k, v in doc.items() if k != "text"},
                "chunk_index": i,
                "total_chunks": len(text_chunks),
            }
            chunks.append(chunk)

    logger.info(f"Created {len(chunks):,} chunks from {len(documents):,} documents")
    return chunks


def ingest_to_chromadb(chunks: list[dict], collection_name: str):
    """Generate embeddings and store in ChromaDB."""
    ensure_dirs([CHROMA_DIR])

    logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    logger.info(f"Initializing ChromaDB at: {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete existing collection if it exists
    try:
        client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Batch ingest
    BATCH_SIZE = 256
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in tqdm(range(total_batches), desc="Ingesting batches"):
        batch = chunks[batch_idx * BATCH_SIZE: (batch_idx + 1) * BATCH_SIZE]

        texts = [c["text"] for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        # ChromaDB metadata must be str/int/float only
        metadatas = []
        for c in batch:
            meta = {
                "doc_id": c["id"],
                "doc_type": c.get("doc_type", "unknown"),
                "loco_id": c.get("loco_id", ""),
                "date": c.get("date", ""),
                "chunk_index": c.get("chunk_index", 0),
            }
            # Add optional metadata fields
            for opt_field in ["technician_id", "inspector_id", "route", "severity_flag", "component", "yard"]:
                if opt_field in c:
                    meta[opt_field] = str(c[opt_field])
            metadatas.append(meta)

        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    final_count = collection.count()
    logger.success(f"ChromaDB ingestion complete: {final_count:,} chunks stored")
    return final_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="railguard_docs")
    args = parser.parse_args()

    logger.info("═" * 60)
    logger.info("RailGuard AI — RAG Ingestion Pipeline")
    logger.info("═" * 60)

    con = duckdb.connect(DB_PATH)
    documents = build_document_corpus(con)
    con.close()

    chunks = chunk_documents(documents)
    count = ingest_to_chromadb(chunks, args.collection)

    logger.success(f"RAG ingestion complete! {count:,} chunks in ChromaDB collection '{args.collection}'")
    logger.info("Next step: python scripts/test_rag.py --query 'traction motor overheating'")


if __name__ == "__main__":
    main()

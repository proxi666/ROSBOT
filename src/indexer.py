import os
import json
import pickle
import shutil
import logging
from typing import List
from tqdm import tqdm
import torch

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(ROOT_DIR, "data_creation", "dataset"))
DB_PERSIST_DIR = os.getenv("DB_PERSIST_DIR", os.path.join(ROOT_DIR, "ros2_rag_db_v2"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ros2_unified")


def _resolve_device() -> str:
    """Resolve device with graceful CPU fallback."""
    if EMBEDDING_DEVICE.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"
    return EMBEDDING_DEVICE


# File paths
FILES = {
    "code": os.path.join(DATA_DIR, "ros2_github.jsonl"),
    "web": os.path.join(DATA_DIR, "ros2_web.jsonl"),
    "book": os.path.join(DATA_DIR, "ros2_books.jsonl"),
}


def load_documents() -> List[Document]:
    """Load and normalize documents from all JSONL corpus files."""
    documents = []

    for corpus_type, file_path in FILES.items():
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}")
            continue

        logger.info(f"Reading {corpus_type} corpus from {file_path}...")

        with open(file_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Parsing {corpus_type}"):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                    text = record.get("text", "")
                    if len(text) < 50:
                        continue  # Skip tiny chunks

                    raw_meta = record.get("metadata", {})

                    # --- METADATA NORMALIZATION ---
                    # IMPORTANT: The key "corpus" is used by retrieve_hybrid() in nodes.py
                    # to filter ChromaDB results. Any change here must be mirrored there.
                    clean_meta = {
                        "corpus": corpus_type,  # 'code', 'web', 'book'
                        "ros_distro": raw_meta.get("ros_distro", "humble"),
                        "repo": raw_meta.get("repo", ""),
                        "path": raw_meta.get("path", ""),
                        "url": raw_meta.get("url", ""),
                        "title": raw_meta.get("title") or raw_meta.get("book_title", ""),
                        "source_type": raw_meta.get("type", "unknown"),
                    }

                    # --- CONTENT FORMATTING ---
                    if corpus_type == "code":
                        repo = clean_meta["repo"]
                        path = clean_meta["path"]
                        page_content = f"Repo: {repo}\nPath: {path}\n\n{text}"
                    elif corpus_type == "book":
                        title = clean_meta["title"]
                        chapter = raw_meta.get("chapter", "")
                        page_content = f"Book: {title}\nChapter: {chapter}\n\n{text}"
                    else:  # web/docs
                        title = clean_meta["title"] or clean_meta["url"]
                        page_content = f"Title: {title}\n\n{text}"

                    documents.append(Document(page_content=page_content, metadata=clean_meta))

                except json.JSONDecodeError:
                    continue

    logger.info(f"Total processed documents: {len(documents)}")
    return documents


def build_index():
    """Build both ChromaDB vector store and BM25 keyword index."""
    # 1. Load Docs
    docs = load_documents()
    if not docs:
        logger.error("No documents found. Cannot build index.")
        return

    # 2. Initialize Embedding Model
    logger.info("Initializing Embedding Model...")
    device = _resolve_device()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    # 3. Build/Reset ChromaDB
    if os.path.exists(DB_PERSIST_DIR):
        logger.info(f"Cleaning existing DB at {DB_PERSIST_DIR}...")
        shutil.rmtree(DB_PERSIST_DIR)

    os.makedirs(DB_PERSIST_DIR, exist_ok=True)

    logger.info("Building Vector Store (ChromaDB)...")
    batch_size = 1000
    vector_store = Chroma(
        persist_directory=DB_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    for i in tqdm(range(0, len(docs), batch_size), desc="Indexing Batches"):
        batch = docs[i : i + batch_size]
        vector_store.add_documents(batch)

    logger.info("Vector Store built.")

    # 4. Build BM25 (Sparse) Index
    logger.info("Building BM25 Index...")
    bm25_retriever = BM25Retriever.from_documents(docs)

    bm25_path = os.path.join(DB_PERSIST_DIR, "bm25_retriever.pkl")
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_retriever, f)

    logger.info(f"BM25 Index saved to {bm25_path}")
    logger.info(f"Indexing complete. {len(docs)} documents indexed.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_index()

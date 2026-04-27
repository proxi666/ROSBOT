import os
import sys
import pickle
import logging

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_bm25():
    logger.info("Starting BM25 Index Generation...")

    db_dir = Config.DB_PERSIST_DIR
    bm25_path = os.path.join(db_dir, "bm25_retriever.pkl")

    if not os.path.exists(db_dir):
        logger.error(f"Vector DB directory not found at: {db_dir}")
        return

    logger.info(f"Loading Vector Store from: {db_dir}")
    embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
    vector_db = Chroma(
        persist_directory=db_dir,
        embedding_function=embeddings,
        collection_name=Config.COLLECTION_NAME,
    )

    logger.info("Fetching all documents from Vector Store...")
    data = vector_db.get()
    texts = data["documents"]
    metadatas = data["metadatas"]

    if not texts:
        logger.warning("No documents found in Vector Store. Cannot build BM25 index.")
        return

    logger.info(f"Found {len(texts)} documents.")

    docs = [Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)]

    logger.info("Building BM25 Retriever...")
    bm25_retriever = BM25Retriever.from_documents(docs)

    logger.info(f"Saving BM25 Index to: {bm25_path}")
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_retriever, f)

    logger.info("BM25 Index created successfully!")


if __name__ == "__main__":
    build_bm25()

import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class Config:
    """
    Centralized configuration for the application.
    All settings validated at import time to fail fast.
    """

    # Server Configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

    # Database Configuration
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DB_PERSIST_DIR = os.getenv("DB_PERSIST_DIR", os.path.join(ROOT_DIR, "ros2_rag_db_v2"))
    CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", os.path.join(DB_PERSIST_DIR, "checkpoints.sqlite"))

    # Model Configuration
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" by default; "groq" requires requirements-cloud.txt
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda")

    # Optional cloud provider settings
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    # Retrieval Configuration
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 5))
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ros2_unified")

    # Timeouts
    SSE_TIMEOUT_SECONDS = int(os.getenv("SSE_TIMEOUT_SECONDS", 300))

    @classmethod
    def validate(cls):
        """Validate configuration at startup. Call this from server lifespan."""
        if cls.LLM_PROVIDER == "groq" and not cls.GROQ_API_KEY:
            logger.warning("LLM_PROVIDER=groq but GROQ_API_KEY is not set. LLM calls will fail.")

        if cls.LLM_PROVIDER not in ("ollama", "groq"):
            raise ValueError(f"Invalid LLM_PROVIDER: {cls.LLM_PROVIDER}. Must be 'ollama' or 'groq'.")

        os.makedirs(cls.DB_PERSIST_DIR, exist_ok=True)
        logger.info(
            f"Config validated: provider={cls.LLM_PROVIDER}, model={cls.LLM_MODEL}, "
            f"db={cls.DB_PERSIST_DIR}, device={cls.EMBEDDING_DEVICE}"
        )

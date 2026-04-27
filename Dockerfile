# Build frontend assets
FROM node:20-bookworm AS frontend_builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

# Python dependencies
FROM python:3.10-slim AS python_deps
ENV VIRTUAL_ENV=/opt/venv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git curl && rm -rf /var/lib/apt/lists/*
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Pre-download the embedding model so the container can run without a network
# after the vector store and Ollama model are available locally.
FROM python_deps AS builder
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY . .
COPY --from=frontend_builder /app/frontend/dist /app/static

# Cache HuggingFace models for offline use
ENV HF_HOME=/opt/hf_cache \
    TRANSFORMERS_CACHE=/opt/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf_cache
RUN python - <<'PY'
from sentence_transformers import SentenceTransformer
SentenceTransformer("BAAI/bge-small-en-v1.5")
PY

# Final runtime image
FROM python:3.10-slim
ENV PATH="/opt/venv/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 libopenblas0 curl procps && rm -rf /var/lib/apt/lists/*
COPY --from=python_deps /opt/venv /opt/venv
WORKDIR /app
COPY --from=builder /app /app
COPY --from=builder /opt/hf_cache /opt/hf_cache
RUN mkdir -p /app/ros2_rag_db_v2

ENV HF_HOME=/opt/hf_cache \
    TRANSFORMERS_CACHE=/opt/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf_cache \
    HF_HUB_OFFLINE=1 \
    LLM_MODEL=qwen2.5-coder:7b \
    LLM_PROVIDER=ollama \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    DB_PERSIST_DIR=/app/ros2_rag_db_v2 \
    CHECKPOINT_DB=/app/checkpoints.sqlite \
    COLLECTION_NAME=ros2_unified \
    PYTHONPATH=/app \
    EMBEDDING_DEVICE=cpu

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
ENTRYPOINT ["/app/rosbot"]

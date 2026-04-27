import os
import sys
import json
import uuid
import asyncio
import uvicorn
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path (once)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.graph import build_graph
from src.config import Config

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------

agent_graph = None
_db_conn = None  # Track connection for cleanup


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    global agent_graph, _db_conn

    logger.info("Initializing Agent Graph...")

    try:
        # 1. Validate configuration
        Config.validate()

        # 2. Pre-warm LLM cache (eliminates cold-start delays)
        from src.nodes import prewarm_llm_cache, prewarm_resources
        prewarm_llm_cache()
        prewarm_resources()

        # 3. Initialize async checkpoint database and build graph
        _db_conn = await aiosqlite.connect(Config.CHECKPOINT_DB)
        memory = AsyncSqliteSaver(_db_conn)
        agent_graph = build_graph(checkpointer=memory)

        logger.info("Agent Graph ready. Server accepting requests.")
        yield

    except Exception as e:
        logger.error(f"Failed to initialize agent graph: {e}", exc_info=True)
        raise

    finally:
        # Cleanup: close database connection
        if _db_conn:
            try:
                await _db_conn.close()
                logger.info("Database connection closed.")
            except Exception as e:
                logger.error(f"Error closing database: {e}")
        logger.info("Server shutdown complete.")


app = FastAPI(title="ROSBOT API", version="1.0.0", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static Files (Frontend)
STATIC_DIR_EXISTS = os.path.exists("/app/static")
if STATIC_DIR_EXISTS:
    app.mount("/assets", StaticFiles(directory="/app/static/assets"), name="assets")

    @app.get("/")
    async def read_root():
        return FileResponse("/app/static/index.html")


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """Health check endpoint for Docker, load balancers, and monitoring."""
    return JSONResponse({
        "status": "healthy" if agent_graph else "initializing",
        "provider": Config.LLM_PROVIDER,
        "model": Config.LLM_MODEL,
    })


# ---------------------------------------------------------------------------
# Chat API
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat response using Server-Sent Events (SSE)."""
    if not agent_graph:
        return JSONResponse(
            status_code=503,
            content={"error": "Agent graph not initialized. Server is starting up."},
        )

    thread_id = request.thread_id or str(uuid.uuid4())
    logger.info(f"Chat request: '{request.message[:80]}...' (thread={thread_id})")

    async def event_generator():
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [HumanMessage(content=request.message)]}

        try:
            async for event in agent_graph.astream_events(inputs, config=config, version="v1"):
                kind = event["event"]

                # Stream tokens from the Generator node only
                if kind == "on_chat_model_stream":
                    meta = event.get("metadata", {})
                    node = meta.get("langgraph_node")
                    if node == "generator":
                        chunk = event["data"]["chunk"]
                        if chunk.content:
                            payload = json.dumps({"type": "token", "content": chunk.content})
                            yield f"data: {payload}\n\n"

                # Status updates on node transitions
                elif kind == "on_chain_start":
                    meta = event.get("metadata", {})
                    node = meta.get("langgraph_node")
                    if node:
                        payload = json.dumps({"type": "status", "content": f"Processing: {node}..."})
                        yield f"data: {payload}\n\n"

            # End of stream
            yield f"data: {json.dumps({'type': 'end', 'thread_id': thread_id})}\n\n"

        except asyncio.CancelledError:
            logger.info(f"SSE stream cancelled by client (thread={thread_id})")
        except Exception as e:
            logger.error(f"Error during streaming: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


@app.get("/chat/{thread_id}")
async def get_chat_history(thread_id: str):
    """Retrieve chat history for a specific thread."""
    if not agent_graph:
        return {"messages": []}

    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = await agent_graph.aget_state(config)
        if not state.values:
            return {"messages": []}

        messages = state.values.get("messages", [])
        formatted_msgs = []
        for msg in messages:
            msg_type = getattr(msg, "type", None)

            if msg_type == "human":
                role = "user"
            elif msg_type == "ai":
                role = "assistant"
            elif isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"

            formatted_msgs.append({"role": role, "content": msg.content})

        return {"messages": formatted_msgs}
    except Exception as e:
        logger.error(f"Error fetching history for {thread_id}: {e}")
        return {"messages": []}


# Catch-all for client-side routing — MUST be after all API routes
if STATIC_DIR_EXISTS:
    @app.get("/{full_path:path}")
    async def catch_all(full_path: str):
        return FileResponse("/app/static/index.html")


if __name__ == "__main__":
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)

import os
import logging
import pickle
from typing import List, Dict, Any

import torch
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

from src.state import AgentState
from src.config import Config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------

def _resolve_device() -> str:
    """Resolve embedding device with graceful CPU fallback."""
    device = Config.EMBEDDING_DEVICE
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable. Falling back to CPU for embeddings.")
        return "cpu"
    return device


# ---------------------------------------------------------------------------
# LLM Factory (provider-agnostic, thread-safe caching)
# ---------------------------------------------------------------------------

_llm_cache: Dict[tuple, Any] = {}


def get_llm(temperature: float = 0, json_mode: bool = False, streaming: bool = False):
    """Get or create a cached LLM instance based on provider configuration.

    Returns a NEW instance if streaming is requested to avoid shared-state
    mutation issues with callbacks. Non-streaming instances are cached.
    """
    provider = Config.LLM_PROVIDER
    cache_key = (provider, temperature, json_mode, streaming)

    if cache_key in _llm_cache:
        return _llm_cache[cache_key]

    if provider == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise RuntimeError(
                "LLM_PROVIDER=groq requires optional cloud dependencies. "
                "Install them with: pip install -r requirements-cloud.txt"
            ) from exc

        model_kwargs = {}
        if json_mode:
            model_kwargs["response_format"] = {"type": "json_object"}

        llm = ChatGroq(
            model=Config.GROQ_MODEL,
            temperature=temperature,
            model_kwargs=model_kwargs,
        )
        logger.info(f"Created ChatGroq instance: model={Config.GROQ_MODEL}, temp={temperature}")

    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "temperature": temperature,
            "streaming": streaming,
            "base_url": Config.OLLAMA_BASE_URL,
        }
        if json_mode:
            kwargs["format"] = "json"

        llm = ChatOllama(model=Config.LLM_MODEL, **kwargs)
        logger.info(f"Created ChatOllama instance: model={Config.LLM_MODEL}, temp={temperature}")

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}")

    _llm_cache[cache_key] = llm
    return llm


def prewarm_llm_cache():
    """Pre-instantiate all LLM configurations used by the graph pipeline."""
    logger.info("Pre-warming LLM cache...")

    # Router & Grader (temperature=0, json_mode=True)
    get_llm(temperature=0, json_mode=True, streaming=False)

    # Contextualizer (temperature=0.7)
    get_llm(temperature=0.7, json_mode=False, streaming=False)

    # Generator (temperature=0.2, streaming=True)
    get_llm(temperature=0.2, json_mode=False, streaming=True)

    logger.info(f"LLM cache warmed with {len(_llm_cache)} configurations")


# ---------------------------------------------------------------------------
# Resources: Vector Store + BM25 (lazy-loaded singletons)
# ---------------------------------------------------------------------------

_vectors = None
_bm25 = None


def get_resources():
    """Lazy-load and cache the vector store and BM25 index."""
    global _vectors, _bm25

    if _vectors is None:
        logger.info(f"Loading Vector Store from {Config.DB_PERSIST_DIR}...")
        device = _resolve_device()
        embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={"device": device},
        )
        _vectors = Chroma(
            persist_directory=Config.DB_PERSIST_DIR,
            embedding_function=embeddings,
            collection_name=Config.COLLECTION_NAME,
        )
        logger.info("Vector Store loaded.")

    if _bm25 is None:
        bm25_path = os.path.join(Config.DB_PERSIST_DIR, "bm25_retriever.pkl")
        if os.path.exists(bm25_path):
            logger.info("Loading BM25 index...")
            with open(bm25_path, "rb") as f:
                _bm25 = pickle.load(f)
            logger.info("BM25 index loaded.")
        else:
            logger.warning(f"BM25 index not found at {bm25_path}. Keyword search disabled.")

    return _vectors, _bm25


def prewarm_resources():
    """Eagerly load embedding model and vector store at startup."""
    get_resources()
    logger.info("Resources pre-warmed (embeddings + vector store).")


# ---------------------------------------------------------------------------
# CATEGORY MAPPING: Router categories → Indexed corpus values
# ---------------------------------------------------------------------------
# Router outputs: "code", "knowledge", "general"
# Indexer stores corpus as: "code", "web", "book"
#
# Mapping:
#   "code"      → filter by corpus == "code"
#   "knowledge" → no corpus filter (search across web + book + code)
#
# The Grader node handles relevance filtering, so "knowledge" queries
# should search broadly across the entire corpus.

_CATEGORY_TO_CORPUS_FILTER = {
    "code": {"corpus": "code"},
    # "knowledge" intentionally has no filter — search all corpora
}


def retrieve_hybrid(query: str, category: str, k_total: int = 5) -> List[Document]:
    """Hybrid retrieval: dense vector search + sparse BM25 keyword search."""
    vector_db, bm25_retriever = get_resources()

    logger.info(f"Searching for: '{query[:80]}...' | category: '{category}'")

    # Build ChromaDB filter based on category
    chroma_filter = _CATEGORY_TO_CORPUS_FILTER.get(category)

    # 1. Vector Search (Dense)
    search_kwargs = {"k": k_total}
    if chroma_filter:
        search_kwargs["filter"] = chroma_filter

    try:
        vector_docs = vector_db.similarity_search(query, **search_kwargs)
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        vector_docs = []

    # 2. Keyword Search (Sparse) — for code queries
    keyword_docs = []
    if category == "code" and bm25_retriever:
        try:
            raw_bm25 = bm25_retriever.invoke(query)
            for doc in raw_bm25:
                if doc.metadata.get("corpus") == "code":
                    keyword_docs.append(doc)
            keyword_docs = keyword_docs[:k_total]
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")

    # 3. Deduplicate & Merge (prioritize vector results)
    seen_ids = set()
    final_docs = []

    for d in vector_docs + keyword_docs:
        doc_id = d.page_content[:100] + str(d.metadata.get("path", ""))
        if doc_id not in seen_ids:
            seen_ids.add(doc_id)
            final_docs.append(d)

    logger.info(f"Retrieved {len(final_docs)} unique documents (vector={len(vector_docs)}, bm25={len(keyword_docs)})")
    return final_docs[:k_total]


# ===========================================================================
# GRAPH NODES — all async for consistency with AsyncSqliteSaver
# ===========================================================================

async def contextualize_query_node(state: AgentState):
    """Rewrite follow-up questions into standalone queries."""
    logger.info("Contextualizing query...")
    messages = state["messages"]
    latest_query = messages[-1].content

    # If first message, no history to contextualize against
    if len(messages) <= 1:
        return {"question": latest_query}

    llm = get_llm(temperature=0.7)

    system_prompt = (
        "Given a chat history and the latest user question which might reference "
        "context in the chat history, formulate a standalone question which can be "
        "understood without the chat history. Do NOT answer the question, just "
        "reformulate it if needed and otherwise return it as is."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()

    try:
        rewritten_query = await chain.ainvoke({
            "chat_history": messages[:-1],
            "question": latest_query,
        })
        logger.info(f"  Original : {latest_query}")
        logger.info(f"  Rewritten: {rewritten_query}")
        return {"question": rewritten_query}
    except Exception as e:
        logger.error(f"Contextualize error: {e}. Using original query.")
        return {"question": latest_query}


async def router_node(state: AgentState):
    """Classify query intent: general, code, or knowledge."""
    query = state.get("question", state["messages"][-1].content)
    logger.info(f"Routing query: {query[:80]}...")

    llm = get_llm(temperature=0, json_mode=True)

    system_prompt = """You are a ROS 2 Senior Engineer. Route the user's query to one of three tools:
1. "general": Greetings, small talk, or questions NOT related to ROS 2/Robotics.
2. "code": For implementation questions, errors, C++/Python syntax, API usage, 'how to write', specific package usage.
3. "knowledge": For conceptual questions, 'what is', 'how does it work', architecture, ecosystem, general ROS 2 info.

Return JSON: {{"category": "general"}} or {{"category": "code"}} or {{"category": "knowledge"}}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    chain = prompt | llm | JsonOutputParser()

    try:
        result = await chain.ainvoke({"question": query})
        category = result.get("category", "knowledge")
        if category not in ("general", "code", "knowledge"):
            logger.warning(f"Router returned unexpected category '{category}'. Defaulting to 'knowledge'.")
            category = "knowledge"
    except Exception as e:
        logger.error(f"Router error: {e}. Defaulting to 'knowledge'.")
        category = "knowledge"

    logger.info(f"  Routed to: {category}")
    return {"classification": category}


async def retriever_node(state: AgentState):
    """Retrieve relevant documents using hybrid search."""
    category = state["classification"]
    query = state.get("question", state["messages"][-1].content)
    logger.info(f"Retrieving for category: {category}")

    docs = retrieve_hybrid(query, category, k_total=Config.RETRIEVAL_TOP_K)
    return {"documents": docs}


async def grader_node(state: AgentState):
    """Grade retrieved documents for relevance, filtering out noise."""
    logger.info("Grading retrieved documents...")

    documents = state.get("documents", [])
    question = state.get("question", state["messages"][-1].content)

    if not documents:
        logger.warning("No documents to grade. Setting fallback.")
        return {"fallback": True}

    llm = get_llm(temperature=0, json_mode=True)

    system_prompt = """You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
It does not need to be a stringent test. The goal is to filter out erroneous retrievals.

Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question.
Provide the binary score as a JSON with a single key 'score' and no preamble or explanation."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ])

    chain = prompt | llm | JsonOutputParser()

    filtered_docs = []
    for i, d in enumerate(documents):
        try:
            score = await chain.ainvoke({"question": question, "document": d.page_content})
            grade = score.get("score", "no")
            if grade == "yes":
                logger.info(f"  Doc {i+1}: RELEVANT")
                filtered_docs.append(d)
            else:
                logger.info(f"  Doc {i+1}: IRRELEVANT (discarded)")
        except Exception as e:
            logger.warning(f"  Doc {i+1}: Grading error ({e}). Keeping document.")
            filtered_docs.append(d)

    if not filtered_docs:
        logger.warning("All documents irrelevant. Falling back to LLM knowledge.")
        return {"documents": [], "fallback": True}

    logger.info(f"Grading complete: {len(filtered_docs)}/{len(documents)} kept")
    return {"documents": filtered_docs, "fallback": False}


async def generator_node(state: AgentState, config: RunnableConfig):
    """Generate the final answer. Streams tokens via LangGraph astream_events."""
    logger.info("Generating answer...")

    # IMPORTANT: Do NOT set .callbacks on the cached LLM instance.
    # Streaming is handled by the server via astream_events, not stdout callbacks.
    llm = get_llm(temperature=0.2, streaming=True)

    docs = state.get("documents", [])
    messages = state["messages"]
    classification = state.get("classification", "knowledge")

    # --- General Chat (No Context) ---
    if classification == "general":
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful ROS 2 Assistant. Answer the user's question directly."),
            ("placeholder", "{messages}"),
        ])
        chain = prompt | llm
        response = await chain.ainvoke({"messages": messages}, config=config)
        return {"messages": [_ensure_ai_message(response)]}

    # --- Fallback (No relevant docs found) ---
    fallback = state.get("fallback", False)
    if fallback or not docs:
        logger.warning("Using internal knowledge (fallback)")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an expert ROS 2 Robotics Software Engineer. The user asked a technical "
             "question, but no relevant documentation was found in the knowledge base. Answer "
             "based on your internal knowledge, but explicitly mention that you are answering "
             "from memory and not from retrieved context."),
            ("placeholder", "{messages}"),
        ])
        chain = prompt | llm
        response = await chain.ainvoke({"messages": messages}, config=config)
        return {"messages": [_ensure_ai_message(response)]}

    # --- Grounded Generation (with retrieved context) ---
    context_str = ""
    for i, d in enumerate(docs):
        meta = d.metadata
        source = meta.get("path") or meta.get("url") or meta.get("title") or "Reference"
        context_str += f"--- Source {i+1}: {source} ---\n{d.page_content}\n\n"

    system_prompt = """You are an expert ROS 2 Robotics Software Engineer.
Your goal is to provide a comprehensive and accurate answer to the user's question.

Use the provided context as a primary resource, but do not be limited by it.
If the context is incomplete or lacks specific details, supplement it with your own expert knowledge.

Guidelines:
- **Synthesize Information**: Combine the retrieved context with your internal knowledge to give the best possible answer.
- **Code Preference**: If the context contains relevant C++ or Python code examples, prioritize using them.
- **Clarity**: Explain concepts clearly, as if teaching a fellow developer.
- **Transparency**: If you are relying significantly on internal knowledge for a specific part of the answer, briefly mention it.
- **Citations**: Cite the source filename from the context where applicable.

Context:
{context}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{messages}"),
    ])

    chain = prompt | llm
    response = await chain.ainvoke(
        {"context": context_str, "messages": messages},
        config=config,
    )

    return {"messages": [_ensure_ai_message(response)]}


def _ensure_ai_message(response) -> AIMessage:
    """Safely convert any LLM response to AIMessage."""
    if isinstance(response, AIMessage):
        return response
    return AIMessage(content=getattr(response, "content", str(response)))

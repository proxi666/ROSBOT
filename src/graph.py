import sqlite3
import logging

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from src.state import AgentState
from src.config import Config
from src.nodes import (
    contextualize_query_node,
    router_node,
    retriever_node,
    grader_node,
    generator_node,
)

logger = logging.getLogger(__name__)


def build_graph(checkpointer=None):
    """Build and compile the LangGraph agent workflow.

    Args:
        checkpointer: A LangGraph checkpointer (sync or async).
                      If None, creates a sync SqliteSaver using Config.CHECKPOINT_DB.
    """
    if checkpointer is None:
        logger.info(f"No checkpointer provided. Creating sync SqliteSaver at {Config.CHECKPOINT_DB}")
        conn = sqlite3.connect(Config.CHECKPOINT_DB, check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    workflow = StateGraph(AgentState)

    # Add Nodes
    workflow.add_node("contextualize", contextualize_query_node)
    workflow.add_node("router", router_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("grader", grader_node)
    workflow.add_node("generator", generator_node)

    # Set Entry Point
    workflow.set_entry_point("contextualize")

    # Edges
    workflow.add_edge("contextualize", "router")

    # Conditional Routing: general skips retrieval
    workflow.add_conditional_edges(
        "router",
        lambda state: state["classification"],
        {
            "general": "generator",
            "code": "retriever",
            "knowledge": "retriever",
        },
    )

    workflow.add_edge("retriever", "grader")
    workflow.add_edge("grader", "generator")
    workflow.add_edge("generator", END)

    compiled = workflow.compile(checkpointer=checkpointer)
    logger.info("Agent graph compiled successfully.")
    return compiled

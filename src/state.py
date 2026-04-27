from typing import TypedDict, List, Literal, Annotated
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    The state of the ROS 2 RAG Agent.
    """

    # Conversation history (User + AI messages)
    messages: Annotated[List[BaseMessage], add_messages]

    # The standalone query (rewritten for context)
    question: str

    # Router output
    classification: Literal["general", "code", "knowledge"]

    # Retrieval results
    documents: List[Document]

    # Fallback flag (True if retrieval failed/irrelevant)
    fallback: bool

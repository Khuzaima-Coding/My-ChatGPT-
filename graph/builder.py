from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from agents.llm_factory import ModelFactory
from config.settings import Settings
from graph.nodes import make_nodes
from graph.state import ChatContext, ChatState


def build_chat_graph(
    *,
    checkpointer: BaseCheckpointSaver,
    store: BaseStore,
    settings: Settings | None = None,
    model_factory: ModelFactory | None = None,
):
    """Compile the chat StateGraph: START -> load_memory -> llm -> save_memory -> END."""
    load_memory, llm, save_memory = make_nodes(
        settings=settings,
        model_factory=model_factory,
    )

    builder = StateGraph(ChatState, context_schema=ChatContext)
    builder.add_node("load_memory", load_memory)
    builder.add_node("llm", llm)
    builder.add_node("save_memory", save_memory)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "llm")
    builder.add_edge("llm", "save_memory")
    builder.add_edge("save_memory", END)

    return builder.compile(checkpointer=checkpointer, store=store)

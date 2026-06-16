"""LangGraph workflow for the Self-Healing RAG loop."""

from __future__ import annotations

import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_community.vectorstores import Chroma

from backend.critic import CriticResult, critique_answer
from backend.generator import build_llm, generate_answer
from backend.logger import get_logger
from backend.reformulator import reformulate_question
from backend.retriever import RetrievedChunk, retrieve
from backend.utils import FALLBACK_ANSWER

logger = get_logger(__name__)


class RagState(TypedDict):
    """State passed through the LangGraph workflow."""

    original_question: str
    current_question: str
    chunks: list[RetrievedChunk]
    answer: str
    critic: CriticResult
    retry_count: int
    max_retries: int
    final_answer: str


def build_rag_graph(
    vectorstore: Chroma,
    config: dict,
):
    """Build and compile the self-healing RAG graph."""
    model = config["models"]["ollama_model"]
    temperature = float(config["models"]["temperature"])
    base_url = os.getenv("OLLAMA_BASE_URL")
    llm = build_llm(model=model, temperature=temperature, base_url=base_url)

    top_k = int(config["rag"]["top_k"])
    threshold = float(config["rag"]["similarity_threshold"])

    def retrieve_node(state: RagState) -> RagState:
        logger.info("Retrieval pour: %s", state["current_question"])
        state["chunks"] = retrieve(
            vectorstore,
            state["current_question"],
            top_k=top_k,
            similarity_threshold=threshold,
        )
        return state

    def generate_node(state: RagState) -> RagState:
        if not state["chunks"]:
            state["answer"] = FALLBACK_ANSWER
            return state
        state["answer"] = generate_answer(llm, state["current_question"], state["chunks"])
        return state

    def critic_node(state: RagState) -> RagState:
        state["critic"] = critique_answer(
            llm,
            state["current_question"],
            state["chunks"],
            state["answer"],
        )
        return state

    def reformulate_node(state: RagState) -> RagState:
        state["retry_count"] += 1
        state["current_question"] = reformulate_question(
            llm,
            state["original_question"],
            state["critic"].reason,
        )
        return state

    def final_node(state: RagState) -> RagState:
        state["final_answer"] = state["answer"]
        return state

    def fallback_node(state: RagState) -> RagState:
        state["final_answer"] = FALLBACK_ANSWER
        return state

    def route_after_critic(state: RagState) -> str:
        critic = state["critic"]
        if critic.grounded:
            return "final_answer"
        if state["retry_count"] < state["max_retries"]:
            return "reformulate"
        return "fallback_answer"

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("critic", critic_node)
    graph.add_node("reformulate", reformulate_node)
    graph.add_node("final_answer", final_node)
    graph.add_node("fallback_answer", fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "final_answer": "final_answer",
            "reformulate": "reformulate",
            "fallback_answer": "fallback_answer",
        },
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("final_answer", END)
    graph.add_edge("fallback_answer", END)
    return graph.compile()


def run_pipeline(vectorstore: Chroma, config: dict, question: str) -> RagState:
    """Run the compiled RAG workflow for a user question."""
    initial: RagState = {
        "original_question": question,
        "current_question": question,
        "chunks": [],
        "answer": "",
        "critic": CriticResult(
            grounded=False,
            confidence=0.0,
            reason="Non évalué.",
            missing_information="",
        ),
        "retry_count": 0,
        "max_retries": int(config["rag"]["max_retries"]),
        "final_answer": "",
    }
    app = build_rag_graph(vectorstore, config)
    return app.invoke(initial)

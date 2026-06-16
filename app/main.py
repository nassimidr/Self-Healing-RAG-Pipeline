"""Streamlit interface for the Self-Healing RAG Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.graph import run_pipeline
from backend.ingestion import extract_pdf_chunks, save_pdf
from backend.utils import FALLBACK_ANSWER, load_config, resolve_project_path, sha256_file
from backend.vectorstore import add_chunks, indexed_hashes, load_vectorstore

load_dotenv(PROJECT_ROOT / ".env")


@st.cache_resource(show_spinner=False)
def get_vectorstore(chroma_path: str, embedding_model: str):
    """Load the persistent vector store once per Streamlit session."""
    return load_vectorstore(Path(chroma_path), embedding_model)


def initialize_state() -> None:
    """Initialize Streamlit session state."""
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)


def main() -> None:
    """Render the Streamlit application."""
    config = load_config()
    initialize_state()

    raw_path = resolve_project_path(config["paths"]["raw_data_path"])
    chroma_path = resolve_project_path(config["paths"]["chroma_path"])
    vectorstore = get_vectorstore(str(chroma_path), config["models"]["embedding_model"])

    st.set_page_config(page_title=config["app"]["title"], page_icon="search", layout="wide")
    st.title(config["app"]["title"])
    st.caption(
        "RAG local avec Ollama, critic agent, reformulation automatique et fallback contrôlé."
    )

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Uploader des PDF",
            type=["pdf"],
            accept_multiple_files=True,
        )
        index_button = st.button("Indexer les documents", type="primary", use_container_width=True)
        st.divider()
        st.metric("top_k", config["rag"]["top_k"])
        st.metric("max_retries", config["rag"]["max_retries"])
        st.metric("modèle", config["models"]["ollama_model"])

    if index_button:
        if not uploaded_files:
            st.warning("Ajoutez au moins un PDF avant d'indexer.")
        else:
            with st.spinner("Indexation des documents..."):
                already_indexed = indexed_hashes(vectorstore)
                total_chunks = 0
                errors: list[str] = []
                skipped: list[str] = []

                for uploaded_file in uploaded_files:
                    try:
                        saved_path = save_pdf(
                            uploaded_file,
                            raw_path,
                            int(config["limits"]["max_pdf_size_mb"]),
                        )
                        file_hash = sha256_file(saved_path)
                        if file_hash in already_indexed:
                            skipped.append(saved_path.name)
                            continue

                        chunks = extract_pdf_chunks(
                            saved_path,
                            int(config["rag"]["chunk_size"]),
                            int(config["rag"]["chunk_overlap"]),
                        )
                        total_chunks += add_chunks(vectorstore, chunks)
                        already_indexed.add(file_hash)
                    except Exception as exc:
                        errors.append(f"{uploaded_file.name}: {exc}")

                if total_chunks:
                    st.success(f"{total_chunks} chunks indexés avec succès.")
                if skipped:
                    st.info("Documents déjà indexés: " + ", ".join(skipped))
                if errors:
                    st.error("Erreurs d'indexation:\n" + "\n".join(errors))

    st.subheader("Question")
    question = st.text_area(
        "Posez une question sur les documents indexés",
        height=110,
        placeholder="Exemple: Quel est le sujet principal du document ?",
    )
    ask_button = st.button("Générer la réponse", type="primary")

    if ask_button:
        if not question.strip():
            st.warning("Saisissez une question avant de générer une réponse.")
        else:
            with st.spinner("Retrieval, génération et vérification en cours..."):
                try:
                    result = run_pipeline(vectorstore, config, question.strip())
                    st.session_state.last_result = result
                    st.session_state.history.insert(
                        0,
                        {
                            "question": question.strip(),
                            "answer": result["final_answer"] or FALLBACK_ANSWER,
                            "attempts": result["retry_count"] + 1,
                        },
                    )
                except Exception as exc:
                    st.error(
                        "Erreur pendant la génération. Vérifiez qu'Ollama tourne et que "
                        "le modèle qwen2.5-coder est disponible."
                    )
                    st.exception(exc)

    result = st.session_state.last_result
    if result:
        critic = result["critic"]
        left, right = st.columns([2, 1])
        with left:
            st.subheader("Réponse finale")
            st.write(result["final_answer"] or FALLBACK_ANSWER)
        with right:
            st.subheader("Critic")
            st.metric("Tentatives", result["retry_count"] + 1)
            st.metric("Grounded", "Oui" if critic.grounded else "Non")
            st.metric("Confidence", f"{critic.confidence:.2f}")
            st.write(critic.reason)
            if critic.missing_information:
                st.caption(f"Information manquante: {critic.missing_information}")

        st.subheader("Sources utilisées")
        chunks = result["chunks"]
        if chunks:
            for chunk in chunks:
                with st.expander(
                    f"{chunk.source} | page {chunk.page} | similarité {chunk.score:.3f}"
                ):
                    st.write(chunk.text)
                    st.caption(f"chunk_id: {chunk.chunk_id}")
        else:
            st.info("Aucune source pertinente récupérée.")

    st.subheader("Historique")
    if not st.session_state.history:
        st.caption("Aucune question posée pour le moment.")
    for item in st.session_state.history:
        with st.expander(item["question"]):
            st.write(item["answer"])
            st.caption(f"Tentatives: {item['attempts']}")


if __name__ == "__main__":
    main()

import os
import warnings

import streamlit as st
from loguru import logger

from src.data_loader.rag_system import RAGSystem


warnings.filterwarnings('ignore')
# Quiet down tokenizers fork/parallelism warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


@st.cache_resource(show_spinner=False)
def _init_services(index_path: str):
    """Initialize long-lived services and load the index exactly once per server process."""
    rag = RAGSystem()
    loaded = rag.vector_store.load_index(index_path)
    return rag, loaded


def main():
    st.set_page_config(page_title="MCB AI", page_icon="🧠", layout="wide")

    st.title("🧠 MCB AI")
    st.caption("Chat over your ingested documents. Ingestion runs via CLI.")

    # Initialize and cache services; load index once per process
    default_index_path = os.getenv("INDEX_PATH", "data/my_rag_index")
    rag_system, index_loaded = _init_services(default_index_path)
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = rag_system
        st.session_state.index_path = default_index_path
        st.session_state.messages = []
        logger.info(f"Index loaded once at startup: {default_index_path} -> {index_loaded}")

    rag_system: RAGSystem = st.session_state.rag_system

    # Chat controls
    # Sidebar actions
    with st.sidebar:
        st.header("Controls")
        st.caption("Clear conversation does not reload the index.")
        if st.button("Clear Conversation"):
            st.session_state.messages = []
            logger.debug("Conversation cleared")

    # Status line
    if index_loaded:
        st.success(f"Index loaded: {st.session_state.index_path}")
        logger.info(f"Index loaded: {st.session_state.index_path}")
    else:
        st.error(
            f"Index not found at '{st.session_state.index_path}'. Run the ingestion CLI and restart this app."
        )
        logger.error(f"Index not found at {st.session_state.index_path}")
        st.stop()

    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input and response
    prompt = st.chat_input("Ask about your documents…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        logger.debug(f"User prompt: {prompt[:120]}{'...' if len(prompt)>120 else ''}")
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    label = rag_system.classify_query(prompt)
                    logger.info(f"Classifier label: {label}")
                except Exception:
                    logger.exception("Query classification failed; defaulting to RAG")
                    label = "RAG"

                if label == "CONVERSATIONAL":
                    answer = rag_system.chat_response(prompt)
                else:
                    answer = rag_system.dual_search_and_aggregate(prompt)
                st.markdown(answer)
        logger.debug(f"Assistant answer length: {len(answer)}")
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()

import os
import warnings
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain.schema import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from loguru import logger

from src.data_loader.ingest_data import DocumentProcessor
from src.data_loader.models import DocumentChunk
from src.data_loader.vector_store import VectorStore


warnings.filterwarnings('ignore')
load_dotenv()


class RAGSystem:
    """Main RAG system orchestrating document processing, retrieval, and generation"""

    def __init__(self, vector_store: VectorStore | None = None):
        logger.debug("Initializing RAGSystem components")
        self.document_processor = DocumentProcessor()
        self.vector_store = vector_store or VectorStore()
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        """Initialize the Groq LLM"""
        try:
            groq_api_key = os.getenv("GROQ_API_KEY")
            model_name = os.getenv("MODEL_NAME", "mixtral-8x7b-32768")  # Default model

            if not groq_api_key:
                # Keep as error because the app cannot operate without it
                st.error("GROQ_API_KEY not found in environment variables!")
                logger.error("Missing GROQ_API_KEY in environment")
                return

            self.llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name=model_name,
                temperature=0.1,
                max_tokens=2048,
            )
            # Do not show Streamlit success banners; log only
            logger.info(f"Initialized Groq LLM with model={model_name}")

        except Exception as e:
            st.error(f"Error initializing LLM: {e}")
            logger.exception("Failed to initialize Groq LLM")

    def process_document(self, file_path: str) -> bool:
        """Process document and build vector index"""
        with st.spinner("Processing document..."):
            chunks = self.document_processor.load_docx_with_pages(file_path)
            if chunks:
                self.vector_store.build_index(chunks)
                return True
        return False

    def dual_search_and_aggregate(self, query: str) -> str:
        """Perform dual search and aggregate results"""

        # Search 1: Direct query search
        logger.debug(f"dual_search_and_aggregate query='{query}'")
        results_1 = self.vector_store.search(query, top_k=3)

        # Search 2: Reformulated query search (add context)
        reformulated_query = f"information about {query} details explanation"
        results_2 = self.vector_store.search(reformulated_query, top_k=3)

        # Combine and deduplicate results
        all_results: List[Tuple[DocumentChunk, float]] = results_1 + results_2
        seen_chunks = set()
        unique_results: List[Tuple[DocumentChunk, float]] = []

        for chunk, score in all_results:
            if chunk.chunk_id not in seen_chunks:
                unique_results.append((chunk, score))
                seen_chunks.add(chunk.chunk_id)

        # Sort by score and take top 3
        unique_results.sort(key=lambda x: x[1], reverse=True)
        top_results = unique_results[:3]

        if not top_results:
            logger.info("No results found for query")
            return "No relevant information found in the document."

        # Prepare context for LLM
        context_parts = []
        page_refs = []

        for chunk, score in top_results:
            context_parts.append(f"Content: {chunk.content}")
            page_refs.append(f"Page {chunk.page_number}")

        context = "\n\n---\n\n".join(context_parts)
        page_reference = "References: " + ", ".join(set(page_refs))

        # Generate response using LLM
        if self.llm:
            try:
                system_prompt = (
                    "You are a helpful assistant that answers questions based on the provided "
                    "document context. Always provide accurate, detailed answers based only on the "
                    "given context. If the context doesn't contain enough information to answer the "
                    "question, say so. Be concise but comprehensive."
                )

                user_prompt = (
                    f"Based on the following context from the document, please answer this question: {query}\n\n"
                    f"Context:\n{context}\n\n"
                    "Please provide a clear, well-structured answer based on the context provided."
                )

                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]

                logger.debug("Invoking LLM with retrieved context")
                response = self.llm.invoke(messages)
                answer = response.content

                # Add page references
                final_answer = f"{answer}\n\n{page_reference}"
                return final_answer

            except Exception as e:
                logger.exception("LLM invocation failed")
                return (
                    f"Error generating response: {e}\n\nRetrieved content:\n{context}\n\n{page_reference}"
                )
        else:
            return f"LLM not available. Retrieved content:\n{context}\n\n{page_reference}"

    def classify_query(self, query: str) -> str:
        """Classify a query as CONVERSATIONAL or RAG using the Groq LLM.

        Returns one of: "CONVERSATIONAL", "RAG" (defaults to RAG on errors).
        """
        if not self.llm:
            logger.warning("LLM not available; defaulting classification to RAG")
            return "RAG"

        system_prompt = (
            "You are a classifier. Output exactly one word without punctuation: "
            "CONVERSATIONAL if the user message is a greeting, small talk, or meta-chat; "
            "RAG if it requires answering from an external document context."
        )
        user_prompt = f"Message: {query}\nLabel:"
        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            resp = self.llm.invoke(messages)
            label = (resp.content or "").strip().upper()
            if "CONVERS" in label:
                return "CONVERSATIONAL"
            return "RAG"
        except Exception:
            logger.exception("Query classification failed")
            return "RAG"

    def chat_response(self, query: str) -> str:
        """General conversational response without RAG retrieval."""
        if not self.llm:
            return "LLM not available."

        system_prompt = (
            "You are a friendly assistant. Engage in brief, helpful small talk. "
            "Do not reference any documents."
        )
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=query)]
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.exception("Conversational reply failed")
            return f"Sorry, I couldn't respond due to an error: {e}"

import pickle
from typing import List, Tuple

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.data_loader.models import DocumentChunk


class VectorStore:
    """Handles vector storage and retrieval using FAISS"""

    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Initializing VectorStore with model={embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index = None
        self.chunks: List[DocumentChunk] = []
        self.dimension = 384  # Dimension for all-MiniLM-L6-v2

    def create_embeddings(self, chunks: List[DocumentChunk]) -> np.ndarray:
        """Create embeddings for document chunks"""
        texts = [chunk.content for chunk in chunks]
        logger.debug(f"Encoding {len(texts)} text(s) into embeddings")
        embeddings = self.embedding_model.encode(texts)
        return embeddings

    def build_index(self, chunks: List[DocumentChunk]):
        """Build FAISS index from document chunks"""
        if not chunks:
            st.error("No chunks to index!")
            logger.warning("build_index called with no chunks")
            return

        self.chunks = chunks
        embeddings = self.create_embeddings(chunks)
        logger.debug(f"Embeddings shape: {getattr(embeddings, 'shape', None)}")

        # Create FAISS index (inner product for cosine similarity with L2-normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        logger.debug("FAISS IndexFlatIP created")

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))

        # Avoid Streamlit success banners in UI context
        logger.info(f"FAISS index built with {len(chunks)} chunks")

    def search(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar chunks"""
        if self.index is None:
            logger.warning("search called before index is built")
            return []

        # Encode query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        logger.debug(f"Search returned indices={indices.tolist()} scores={scores.tolist()}")

        results: List[Tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def save_index(self, filepath: str):
        """Save the FAISS index and chunks to disk"""
        if self.index is not None:
            faiss.write_index(self.index, f"{filepath}.index")
            with open(f"{filepath}.chunks", "wb") as f:
                pickle.dump(self.chunks, f)
            # Avoid Streamlit success banners; use logs instead
            logger.info(f"Saved index to {filepath}.index and chunks to {filepath}.chunks")

    def load_index(self, filepath: str) -> bool:
        """Load the FAISS index and chunks from disk"""
        try:
            self.index = faiss.read_index(f"{filepath}.index")
            with open(f"{filepath}.chunks", "rb") as f:
                self.chunks = pickle.load(f)
            # Avoid Streamlit success banners in app; log only
            logger.info(f"Loaded index from {filepath}.index with {len(self.chunks)} chunk(s)")
            return True
        except Exception as e:
            st.error(f"Error loading index: {e}")
            logger.exception(f"Failed to load index at base path: {filepath}")
            return False

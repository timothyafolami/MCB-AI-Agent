import streamlit as st
from typing import List

import mammoth
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src.data_loader.models import DocumentChunk


class DocumentProcessor:
    """Handles document loading and preprocessing"""

    def __init__(self):
        logger.debug("Initializing DocumentProcessor with RecursiveCharacterTextSplitter")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_docx_with_pages(self, file_path: str) -> List[DocumentChunk]:
        """Load DOCX and extract text with page information, skipping images"""
        logger.info(f"Loading DOCX: {file_path}")
        chunks: List[DocumentChunk] = []

        try:
            # Method 1: Using python-docx (simpler but less page info)
            doc = Document(file_path)
            full_text = ""
            current_page = 1

            for paragraph in doc.paragraphs:
                if paragraph.text.strip():  # Skip empty paragraphs
                    full_text += paragraph.text + "\n"

            # Split text into chunks
            text_chunks = self.text_splitter.split_text(full_text)
            logger.debug(f"Split into {len(text_chunks)} chunk(s) via python-docx")

            for i, chunk in enumerate(text_chunks):
                # Estimate page number based on chunk position
                estimated_page = min(current_page + (i // 3), len(text_chunks))
                chunks.append(DocumentChunk(
                    content=chunk,
                    page_number=estimated_page,
                    chunk_id=i,
                    metadata={"source": file_path, "method": "docx"}
                ))
            logger.info(f"Created {len(chunks)} chunk(s) from {file_path} using python-docx")

        except Exception as e:
            st.error(f"Error processing DOCX with python-docx: {e}")
            logger.exception("Fallback to mammoth due to error with python-docx")

            # Fallback: Try mammoth for better text extraction
            try:
                with open(file_path, "rb") as docx_file:
                    result = mammoth.extract_raw_text(docx_file)
                    text = result.value

                    text_chunks = self.text_splitter.split_text(text)
                    logger.debug(f"Split into {len(text_chunks)} chunk(s) via mammoth")

                    for i, chunk in enumerate(text_chunks):
                        estimated_page = (i // 3) + 1
                        chunks.append(DocumentChunk(
                            content=chunk,
                            page_number=estimated_page,
                            chunk_id=i,
                            metadata={"source": file_path, "method": "mammoth"}
                        ))

            except Exception as e2:
                st.error(f"Error with mammoth fallback: {e2}")
                logger.exception("Mammoth fallback failed")
                return []

        logger.debug(f"Returning {len(chunks)} chunk(s) for {file_path}")
        return chunks

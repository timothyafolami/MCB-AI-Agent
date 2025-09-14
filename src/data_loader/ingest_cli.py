import argparse
import os
from typing import List
from pathlib import Path
from loguru import logger

# Quiet down tokenizers fork/parallelism warnings for CLI environment
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Support running either as a module (python -m src.data_loader.ingest_cli)
# or directly from its folder (python ingest_cli.py)
try:
    from src.data_loader.ingest_data import DocumentProcessor
    from src.data_loader.models import DocumentChunk
    from src.data_loader.vector_store import VectorStore
except ModuleNotFoundError:
    import sys
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.data_loader.ingest_data import DocumentProcessor
    from src.data_loader.models import DocumentChunk
    from src.data_loader.vector_store import VectorStore


def collect_docx_files(file: str | None, directory: str | None) -> List[str]:
    logger.debug(f"Collecting .docx files from file={file} directory={directory}")
    paths: List[str] = []
    if file:
        if not os.path.isfile(file):
            logger.error(f"File not found: {file}")
            raise FileNotFoundError(f"File not found: {file}")
        if not file.lower().endswith(".docx"):
            logger.error("Only .docx files are supported")
            raise ValueError("Only .docx files are supported")
        paths.append(file)
    if directory:
        if not os.path.isdir(directory):
            logger.error(f"Directory not found: {directory}")
            raise NotADirectoryError(f"Directory not found: {directory}")
        for root, _dirs, files in os.walk(directory):
            for fname in files:
                if fname.lower().endswith(".docx"):
                    paths.append(os.path.join(root, fname))
    # dedupe while preserving order
    seen = set()
    unique_paths = []
    for p in paths:
        if p not in seen:
            unique_paths.append(p)
            seen.add(p)
    logger.info(f"Found {len(unique_paths)} .docx file(s)")
    return unique_paths


def ingest(out: str, files: List[str], embedding_model: str = "all-MiniLM-L6-v2") -> None:
    logger.info(f"Starting ingestion with model={embedding_model} -> out='{out}'")
    processor = DocumentProcessor()
    store = VectorStore(embedding_model_name=embedding_model)

    all_chunks: List[DocumentChunk] = []
    for fp in files:
        logger.info(f"Processing file: {fp}")
        chunks = processor.load_docx_with_pages(fp)
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.error("No chunks produced from input files.")
        raise RuntimeError("No chunks produced from input files.")

    # Reassign chunk_id to be unique across files
    reassigned: List[DocumentChunk] = []
    for i, ch in enumerate(all_chunks):
        reassigned.append(
            DocumentChunk(
                content=ch.content,
                page_number=ch.page_number,
                chunk_id=i,
                metadata=ch.metadata,
            )
        )

    logger.info(f"Total chunks after reassignment: {len(reassigned)}")
    store.build_index(reassigned)

    out_dir = os.path.dirname(out) or "."
    os.makedirs(out_dir, exist_ok=True)
    store.save_index(out)
    logger.success(f"Saved index to: {out}.index and {out}.chunks")


def main():
    parser = argparse.ArgumentParser(description="Ingest DOCX files into a FAISS index")
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--file", "-f", help="Path to a .docx file (repo-relative or absolute)")
    src.add_argument("--dir", "-d", help="Directory to recursively find .docx files (default: ./data)")
    parser.add_argument(
        "--out",
        "-o",
        default="data/my_rag_index",
        help="Output base path for the index (no extension). Default: data/my_rag_index",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer embedding model name (default: all-MiniLM-L6-v2)",
    )

    args = parser.parse_args()
    # Resolve repo root and convert relative paths to repo-relative so
    # running from any CWD (including src/data_loader) works consistently.
    repo_root = Path(__file__).resolve().parents[2]
    logs_dir = repo_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger.add(logs_dir / "ingest.log", rotation="10 MB", retention=5)
    logger.info(f"Repo root resolved to: {repo_root}")

    def repo_path(p: str | None) -> str | None:
        if not p:
            return None
        pp = Path(p)
        return str(pp if pp.is_absolute() else (repo_root / pp))

    # Default to the project's ./data directory if neither file nor dir provided
    if not args.file and not args.dir:
        args.dir = str(repo_root / "data")
    else:
        args.dir = repo_path(args.dir)
        args.file = repo_path(args.file)

    args.out = repo_path(args.out)  # ensure index path is repo-relative if not absolute

    files = collect_docx_files(args.file, args.dir)
    if not files:
        raise SystemExit("No .docx files found to ingest in the specified location")

    logger.info(f"Found {len(files)} file(s) for ingestion")
    ingest(args.out, files, embedding_model=args.model)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Ingestion failed with an unhandled exception")
        raise

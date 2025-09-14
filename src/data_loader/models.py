from dataclasses import dataclass
from typing import Dict


@dataclass
class DocumentChunk:
    content: str
    page_number: int
    chunk_id: int
    metadata: Dict = None


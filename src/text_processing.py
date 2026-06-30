from dataclasses import dataclass
from re import split

from src.document_loader import Document


@dataclass
class Chunk:
    source: str
    text: str


def chunk_document(document: Document, max_words: int = 85, overlap: int = 15) -> list[Chunk]:
    words = document.text.split()
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must be non-negative and smaller than max_words")

    chunks: list[Chunk] = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if window:
            chunks.append(Chunk(source=document.source, text=" ".join(window)))
        if start + max_words >= len(words):
            break
    return chunks


def chunk_documents(documents: list[Document], max_words: int = 85, overlap: int = 15) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_words=max_words, overlap=overlap))
    return chunks


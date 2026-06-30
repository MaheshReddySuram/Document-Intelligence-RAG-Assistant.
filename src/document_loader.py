from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str
    text: str


def load_text_documents(folder: Path) -> list[Document]:
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")

    documents: list[Document] = []
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(Document(source=path.name, text=text))

    if not documents:
        raise ValueError(f"No .txt documents found in: {folder}")

    return documents


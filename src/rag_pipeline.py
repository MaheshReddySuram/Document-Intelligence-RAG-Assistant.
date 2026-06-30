from pathlib import Path

from src.document_loader import load_text_documents
from src.text_processing import chunk_documents
from src.vector_store import LocalVectorStore, SearchResult


class RAGPipeline:
    def __init__(self, vector_store: LocalVectorStore):
        self.vector_store = vector_store

    @classmethod
    def from_folder(cls, folder: Path) -> "RAGPipeline":
        documents = load_text_documents(folder)
        chunks = chunk_documents(documents)
        return cls(LocalVectorStore(chunks))

    def answer(self, question: str, top_k: int = 3) -> dict:
        results = self.vector_store.search(question, top_k=top_k)
        answer = self._build_grounded_answer(question, results)
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"source": result.source, "text": result.text, "score": result.score}
                for result in results
            ],
        }

    def _build_grounded_answer(self, question: str, results: list[SearchResult]) -> str:
        if not results or results[0].score <= 0:
            return (
                "I could not find enough supporting context in the indexed documents "
                "to answer this question reliably."
            )

        context = " ".join(result.text for result in results if result.score > 0)
        return (
            "Based on the retrieved document context, the answer should be grounded in "
            f"the following information: {context}"
        )


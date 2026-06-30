from dataclasses import dataclass
from math import log, sqrt
from re import findall
from collections import Counter

from src.text_processing import Chunk


@dataclass
class SearchResult:
    source: str
    text: str
    score: float


class LocalVectorStore:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self.documents = [_tokenize(chunk.text) for chunk in chunks]
        self.idf = _compute_idf(self.documents)
        self.vectors = [_tf_idf(tokens, self.idf) for tokens in self.documents]

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        query_vector = _tf_idf(_tokenize(query), self.idf)
        scores = [_cosine_similarity(query_vector, vector) for vector in self.vectors]
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]

        results: list[SearchResult] = []
        for index in ranked:
            chunk = self.chunks[index]
            results.append(
                SearchResult(
                    source=chunk.source,
                    text=chunk.text,
                    score=float(scores[index]),
                )
            )
        return results


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in findall(r"[A-Za-z0-9]+", text)]


def _compute_idf(documents: list[list[str]]) -> dict[str, float]:
    document_count = len(documents)
    document_frequency: Counter[str] = Counter()
    for tokens in documents:
        document_frequency.update(set(tokens))
    return {
        token: log((1 + document_count) / (1 + frequency)) + 1
        for token, frequency in document_frequency.items()
    }


def _tf_idf(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    return {
        token: (count / total) * idf.get(token, 0.0)
        for token, count in counts.items()
    }


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    common = set(left).intersection(right)
    numerator = sum(left[token] * right[token] for token in common)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)

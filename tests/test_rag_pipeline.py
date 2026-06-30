import unittest
from pathlib import Path

from src.document_loader import Document
from src.rag_pipeline import RAGPipeline
from src.text_processing import chunk_document


class RAGPipelineTests(unittest.TestCase):
    def test_chunk_document_creates_overlapping_chunks(self):
        document = Document(source="sample.txt", text=" ".join(str(i) for i in range(30)))
        chunks = chunk_document(document, max_words=10, overlap=2)

        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0].source, "sample.txt")
        self.assertTrue(chunks[1].text.startswith("8 9"))

    def test_pipeline_retrieves_relevant_context(self):
        pipeline = RAGPipeline.from_folder(Path("sample_docs"))
        result = pipeline.answer("How should duplicate inventory records be handled?", top_k=2)

        self.assertIn("duplicate inventory records", result["answer"].lower())
        self.assertGreater(result["sources"][0]["score"], 0)


if __name__ == "__main__":
    unittest.main()


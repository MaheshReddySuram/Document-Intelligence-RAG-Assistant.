import argparse
from pathlib import Path

from src.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Document Intelligence RAG Assistant")
    parser.add_argument(
        "--docs",
        default="sample_docs",
        help="Folder containing .txt documents to index.",
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Question to answer from the indexed documents.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of document chunks to retrieve.",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline.from_folder(Path(args.docs))
    answer = pipeline.answer(args.question, top_k=args.top_k)

    print("\nAnswer")
    print("------")
    print(answer["answer"])
    print("\nRetrieved Context")
    print("-----------------")
    for idx, source in enumerate(answer["sources"], start=1):
        print(f"{idx}. {source['source']} | score={source['score']:.3f}")
        print(source["text"])
        print()


if __name__ == "__main__":
    main()


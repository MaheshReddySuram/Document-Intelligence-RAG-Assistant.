# Document Intelligence RAG Assistant

A lightweight Retrieval-Augmented Generation (RAG) project that answers questions from uploaded text documents. The project demonstrates the core RAG flow used in document question-answering systems: ingestion, chunking, embedding-style retrieval, context selection, and grounded response generation.

## Project Timeline

February 2026 - May 2026

## Why This Project

Organizations store useful information in policy documents, manuals, notes, PDFs, and text files. Searching manually is slow, and generic LLM answers may not be grounded in the source material. This project shows how to build a document assistant that retrieves relevant context first and then uses that context to answer user questions.

## Features

- Load local text documents from a folder.
- Split long documents into smaller searchable chunks.
- Build a lightweight local vector-style index using TF-IDF similarity.
- Retrieve the most relevant chunks for a user question.
- Generate grounded answers from retrieved context.
- Run from a command-line demo without requiring paid APIs.
- Includes unit tests for chunking and retrieval behavior.

## Architecture

```text
Documents -> Text Loader -> Chunking -> Vector Index -> Retriever -> Answer Generator
```

## Tech Stack

- Python
- SQL/data-engineering style preprocessing concepts
- RAG workflow
- Embeddings and vector-search concepts
- TF-IDF retrieval for local demo
- FastAPI-ready project structure
- Pytest/unittest style validation
- Git

## Folder Structure

```text
document-intelligence-rag-assistant/
  app.py
  requirements.txt
  README.md
  src/
    __init__.py
    document_loader.py
    rag_pipeline.py
    text_processing.py
    vector_store.py
  sample_docs/
    warehouse_policy.txt
    support_manual.txt
  tests/
    test_rag_pipeline.py
```

## Run Locally

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a sample question:

```bash
python app.py --question "How should duplicate inventory records be handled?"
```

Run tests:

```bash
python -m unittest discover tests
```

## Resume Description

Built a Document Intelligence RAG Assistant to answer questions from uploaded documents using Python-based ingestion, chunking, retrieval, and grounded response generation. Implemented document preprocessing, semantic search concepts, context retrieval, and prompt-style answer generation to reduce unsupported responses.


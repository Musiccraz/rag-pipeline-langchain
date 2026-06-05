# RAG Pipeline — LangChain + OpenAI + ChromaDB

A Retrieval-Augmented Generation (RAG) pipeline built with LangChain that loads web content, indexes it into a vector store, and answers questions using only retrieved context.

## Features
- Web scraping and document loading via `WebBaseLoader`
- Text splitting with `RecursiveCharacterTextSplitter` (tiktoken-based)
- Vector embeddings using OpenAI Embeddings stored in ChromaDB
- Question answering using retrieved context only — no hallucination
- Cosine similarity exploration to understand semantic search
- LangSmith tracing integration for observability

## Tech Stack
- Python, LangChain, LangChain Community
- OpenAI GPT-3.5-turbo + OpenAI Embeddings
- ChromaDB (vector store)
- tiktoken (token counting)
- LangSmith (tracing)

## Pipeline Flow

```
Web URL → Load → Split → Embed → ChromaDB
                                     ↓
User Question → Retriever → Context + Question → LLM → Answer
```

## Setup

```bash
pip install langchain langchain_community langchain-openai langchainhub chromadb tiktoken
```

Create a `.env` file:
```
OPENAI_API_KEY=your_openai_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
```

## Run

Open and run `Rag_project_2.ipynb` in Jupyter or VS Code.

## Example

```python
rag_chain.invoke("What is Task Decomposition?")
```

## What You'll Learn
- How RAG pipelines are structured end to end
- How chunk size and overlap affect retrieval quality
- How cosine similarity works between embedded vectors
- How to use LangSmith to trace and debug LangChain runs

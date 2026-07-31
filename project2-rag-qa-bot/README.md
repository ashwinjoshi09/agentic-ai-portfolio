# Oracle EBS Knowledge Assistant (RAG Bot)

## Business Problem
Generic LLMs don't know internal company documentation, runbooks, or environment-specific
troubleshooting steps. This project grounds an LLM's answers in real Oracle EBS support
documentation using Retrieval-Augmented Generation (RAG), so answers are based on actual
internal knowledge rather than general training data.

## What It Does
1. Chunks internal `.txt` documentation and stores it in a local vector database (ChromaDB)
2. Takes a natural-language question, retrieves the most relevant chunks by semantic similarity
3. Feeds those chunks to an LLM (Llama 3.3 70B via Groq) to generate a grounded, cited answer

## Tech Stack
- Python 3.10
- ChromaDB (local vector database, sentence-transformer embeddings)
- Groq API (Llama 3.3 70B) for answer generation
- python-dotenv for API key management

## How to Run
1. Clone this repo
2. `python -m venv venv`
3. `venv\Scripts\activate` (Windows)
4. `pip install chromadb python-dotenv openai`
5. Create a `.env` file: `GROQ_API_KEY=your_key_here`
6. Add your own `.txt` documentation files to the `docs/` folder
7. Build the knowledge base: `python build_knowledge_base.py`
8. Run the assistant: `python rag_bot.py`

## Example
Your question: Why is my GL period close stuck?

ANSWER: A GL period close can appear stuck for a few reasons: unposted subledger
journals still pending transfer, a hung concurrent program like Create Accounting,
or unreconciled intercompany balances blocking validation. Run the Period Close
Exceptions Report to identify what's blocking it. (Source: gl_period_close.txt)

## Author
Built by Ashwin Joshi as part of a career transition from Oracle EBS Administration to
Agentic AI Engineering, applying real enterprise support scenarios to demonstrate
practical RAG implementation.
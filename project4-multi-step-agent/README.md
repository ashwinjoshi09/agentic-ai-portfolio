# Oracle EBS Multi-Step Support Agent

## Business Problem
Real enterprise support workflows aren't single-step. A realistic flow looks like:
user reports an issue → check if it's a known problem → search for a documented fix →
draft a response, or escalate to a human if no fix is found. This project simulates
that complete workflow as an autonomous multi-step AI agent.

## What It Does
1. **Searches a knowledge base** (RAG over internal Oracle EBS documentation) for a
   relevant known fix to the reported issue
2. **Checks for a related existing ticket** (tool calling against a ticketing system)
   if a ticket ID is provided
3. **Decides the appropriate action**: drafts a grounded, helpful reply if a confident
   fix is found, or drafts a professional escalation summary for a human specialist
   if not — rather than guessing or hallucinating an answer

## Why This Matters
This demonstrates the core pattern behind real "agentic AI" systems: combining retrieval,
tool use, and autonomous decision-making into a single workflow that mirrors how human
support teams actually operate — built by someone with 13 years of hands-on Oracle EBS
support experience.

## Tech Stack
- Python 3.10
- ChromaDB (local vector database) for RAG
- Groq API (Llama 3.3 70B) for generation and decision-making
- Streamlit for the interactive UI
- A local JSON file simulating a real ticketing system

## Architecture
User issue description
|
v
[Step 1] Search knowledge base (RAG) --> relevant docs + confidence score
|
v
[Step 2] Check related ticket (tool call) --> ticket status, if provided
|
v
[Step 3] Decide: confident fix found?
| |
YES NO
| |
Draft reply Draft escalation

## How to Run
1. Clone this repo
2. `python -m venv venv`
3. `venv\Scripts\activate` (Windows)
4. `python -m pip install chromadb openai python-dotenv streamlit`
5. Create a `.env` file: `GROQ_API_KEY=your_key_here`
6. Add your own `.txt` docs to `docs/`, then run `python build_knowledge_base.py`
7. Launch the app: `streamlit run app.py`

## Known Limitations
- Confidence threshold (distance < 1.0) for "good enough" KB match was tuned manually
  on a small sample knowledge base; a production system would need a larger, more
  diverse test set to calibrate this properly
- Open-source model tool-calling reliability is imperfect on edge cases (see Project 3's
  README for documented examples) — this project inherits that same underlying limitation

## Author
Built by Ashwin Joshi as the flagship project of a career transition from Oracle EBS
Administration to Agentic AI Engineering — combining 13 years of enterprise support
experience with practical, hands-on agentic AI implementation.
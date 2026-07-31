# Oracle EBS Ticket Support Agent (Tool-Calling)

## Business Problem
Support agents (human or AI) need to look up real ticket data to answer questions accurately.
This project demonstrates an LLM that can decide, on its own, when to call a function to
retrieve real data — rather than guessing or hallucinating an answer.

## What It Does
- Takes a natural-language question about a support ticket
- The LLM decides whether it needs to look up ticket data, and calls a Python function to do so
- Returns a natural-language answer grounded in the real (mock) database result
- Falls back gracefully if the tool call fails, rather than crashing

## Tech Stack
- Python 3.10
- Groq API (Llama 3.3 70B) with function/tool calling
- A local JSON file simulating a real ticketing system database

## How to Run
1. Clone this repo
2. `python -m venv venv`
3. `venv\Scripts\activate` (Windows)
4. `pip install openai python-dotenv`
5. Create a `.env` file: `GROQ_API_KEY=your_key_here`
6. Run: `python action_agent.py`

## Known Limitations
- Open-source models occasionally hallucinate tool names not provided to them (e.g.,
  attempting to call a "web search" tool that doesn't exist) — mitigated with an explicit
  system prompt restricting available tools.
- Tool-call formatting can be inconsistent for edge cases like non-existent records;
  a fallback path handles this gracefully rather than crashing, though retry behavior
  isn't perfectly deterministic.

## Author
Built by [Your Name] as part of a career transition from Oracle EBS Administration to
Agentic AI Engineering.
import os
import json
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from ticket_functions import get_ticket_status

load_dotenv()

# Set up connections
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="oracle_ebs_docs")

llm_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

def search_knowledge_base(issue_description, n_results=2):
    """Step 1: Search docs for a relevant known fix."""
    results = collection.query(query_texts=[issue_description], n_results=n_results)
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    distances = results["distances"][0]
    return chunks, sources, distances

def check_existing_ticket(ticket_id):
    """Step 2: Check if this issue matches a known ticket."""
    return get_ticket_status(ticket_id)

def generate_response(issue_description, kb_chunks, kb_sources, kb_distances, ticket_info=None):
    """Step 3: Decide and draft the appropriate response."""

    # Consider it a "good match" only if the closest chunk is reasonably relevant
    has_good_kb_match = len(kb_distances) > 0 and kb_distances[0] < 1.0

    context_text = "\n\n".join([
        f"[Source: {src}]\n{chunk}" for chunk, src in zip(kb_chunks, kb_sources)
    ])

    ticket_context = ""
    if ticket_info and "error" not in ticket_info:
        ticket_context = f"\n\nEXISTING TICKET FOUND:\n{json.dumps(ticket_info, indent=2)}"

    if has_good_kb_match:
        instruction = "A relevant fix was found in the knowledge base. Draft a helpful, professional reply to the user explaining the likely cause and resolution steps, citing the source document."
    else:
        instruction = "No confident match was found in the knowledge base. Draft a professional escalation summary for the support team, including what the user reported and noting that no known fix was found, so a human specialist should investigate."

    prompt = f"""You are an Oracle EBS support assistant.

USER'S ISSUE:
{issue_description}

KNOWLEDGE BASE CONTEXT:
{context_text}
{ticket_context}

INSTRUCTION: {instruction}
"""

    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content, has_good_kb_match

def handle_issue(issue_description, related_ticket_id=None):
    print(f"\n{'='*60}")
    print(f"ISSUE: {issue_description}")
    print('='*60)

    # Step 1: Search knowledge base
    print("\n[Step 1] Searching knowledge base...")
    kb_chunks, kb_sources, kb_distances = search_knowledge_base(issue_description)
    print(f"  Top match: {kb_sources[0]} (distance: {kb_distances[0]:.3f})")

    # Step 2: Check ticket if an ID was provided
    ticket_info = None
    if related_ticket_id:
        print(f"\n[Step 2] Checking ticket {related_ticket_id}...")
        ticket_info = check_existing_ticket(related_ticket_id)
        print(f"  Ticket info: {ticket_info}")

    # Step 3: Generate final response
    print("\n[Step 3] Generating response...")
    response_text, was_fix_found = generate_response(
        issue_description, kb_chunks, kb_sources, kb_distances, ticket_info
    )

    action_taken = "REPLY DRAFTED (fix found)" if was_fix_found else "ESCALATION DRAFTED (no fix found)"
    print(f"\n[Action: {action_taken}]")
    print(f"\n{response_text}")

# Test with a few scenarios
if __name__ == "__main__":
    handle_issue("My GL period close seems to be stuck and won't complete")
    handle_issue("The concurrent program for payables import has been hanging for hours", related_ticket_id="4524")
    handle_issue("My screen shows a weird purple flickering when I open Oracle Forms")  # should trigger escalation
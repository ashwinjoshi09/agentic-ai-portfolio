import os
import json
from typing import TypedDict, Optional
from dotenv import load_dotenv
import chromadb
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from ticket_functions import get_ticket_status

load_dotenv()

# Set up connections
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="oracle_ebs_docs")

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))


# --- Step 1: Define the State ---
# This is the "shared clipboard" that flows through every node in the graph
class AgentState(TypedDict):
    issue_description: str
    ticket_id: Optional[str]
    kb_chunks: list
    kb_sources: list
    kb_distance: float
    ticket_info: Optional[dict]
    has_good_match: bool
    final_response: str


# --- Step 2: Define Each Node (each one is just a function) ---

def search_kb_node(state: AgentState) -> AgentState:
    """Node 1: Search the knowledge base."""
    results = collection.query(query_texts=[state["issue_description"]], n_results=2)
    state["kb_chunks"] = results["documents"][0]
    state["kb_sources"] = results["metadatas"][0]
    state["kb_distance"] = results["distances"][0][0]
    print(f"  [Node: search_kb] Top match: {state['kb_sources'][0]['source']} (distance: {state['kb_distance']:.3f})")
    return state

def check_ticket_node(state: AgentState) -> AgentState:
    """Node 2: Check for a related ticket, if one was provided."""
    if state.get("ticket_id"):
        state["ticket_info"] = get_ticket_status(state["ticket_id"])
        print(f"  [Node: check_ticket] {state['ticket_info']}")
    else:
        state["ticket_info"] = None
    return state

def decide_node(state: AgentState) -> AgentState:
    """Node 3: Decide whether we have a confident fix."""
    state["has_good_match"] = state["kb_distance"] < 1.0
    print(f"  [Node: decide] Confident match: {state['has_good_match']}")
    return state

def draft_reply_node(state: AgentState) -> AgentState:
    """Node 4a: Draft a helpful reply (runs only if a good match was found)."""
    context = "\n\n".join([
        f"[Source: {src['source']}]\n{chunk}"
        for chunk, src in zip(state["kb_chunks"], state["kb_sources"])
    ])
    prompt = f"""You are an Oracle EBS support assistant. A relevant fix was found. Draft a helpful reply.

ISSUE: {state['issue_description']}
KNOWLEDGE BASE: {context}
"""
    response = llm.invoke(prompt)
    state["final_response"] = response.content
    print("  [Node: draft_reply] Reply drafted.")
    return state

def draft_escalation_node(state: AgentState) -> AgentState:
    """Node 4b: Draft an escalation (runs only if no good match was found)."""
    prompt = f"""You are an Oracle EBS support assistant. No confident fix was found in the knowledge base.
Draft a professional escalation summary for a human specialist.

ISSUE: {state['issue_description']}
"""
    response = llm.invoke(prompt)
    state["final_response"] = response.content
    print("  [Node: draft_escalation] Escalation drafted.")
    return state


# --- Step 3: Define the Routing Logic (the "conditional edge") ---

def route_after_decision(state: AgentState) -> str:
    """This function decides which node runs next, based on state."""
    if state["has_good_match"]:
        return "draft_reply"
    else:
        return "draft_escalation"


# --- Step 4: Build the Graph ---

graph = StateGraph(AgentState)

graph.add_node("search_kb", search_kb_node)
graph.add_node("check_ticket", check_ticket_node)
graph.add_node("decide", decide_node)
graph.add_node("draft_reply", draft_reply_node)
graph.add_node("draft_escalation", draft_escalation_node)

graph.set_entry_point("search_kb")
graph.add_edge("search_kb", "check_ticket")
graph.add_edge("check_ticket", "decide")
graph.add_conditional_edges(
    "decide",
    route_after_decision,
    {
        "draft_reply": "draft_reply",
        "draft_escalation": "draft_escalation",
    }
)
graph.add_edge("draft_reply", END)
graph.add_edge("draft_escalation", END)

app = graph.compile()


# --- Step 5: Run It ---

def handle_issue(issue_description, ticket_id=None):
    print(f"\n{'='*60}")
    print(f"ISSUE: {issue_description}")
    print('='*60)

    initial_state = {
        "issue_description": issue_description,
        "ticket_id": ticket_id,
        "kb_chunks": [],
        "kb_sources": [],
        "kb_distance": 0.0,
        "ticket_info": None,
        "has_good_match": False,
        "final_response": "",
    }

    result = app.invoke(initial_state)
    print(f"\n{result['final_response']}")


if __name__ == "__main__":
    handle_issue("My GL period close seems to be stuck and won't complete")
    handle_issue("The concurrent program for payables import has been hanging for hours", ticket_id="4524")
    handle_issue("My screen shows a weird purple flickering when I open Oracle Forms")
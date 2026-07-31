# Day 11-15 — Code Review & Self-Test: Multi-Step Agent + Streamlit + LangGraph

Same format as before — read each section, quiz yourself, then check answers at the bottom.

---

# DAY 11-13: `multi_step_agent.py` and `app.py`

## Script 1: `multi_step_agent.py`

### What's New Here
This script doesn't introduce many brand-new Python concepts — it's mostly **combining** things you already know (RAG from Project 2, tool calling from Project 3) into one coordinated flow. The real learning here is about **orchestration logic**: deciding what runs, in what order, and how to branch based on results.

### Code Explained

```python
def search_knowledge_base(issue_description, n_results=2):
    results = collection.query(query_texts=[issue_description], n_results=n_results)
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    distances = results["distances"][0]
    return chunks, sources, distances
```
- This should look familiar from Project 2 — same Chroma query pattern.
- Notice it `return`s **three** values this time (a triple, not just a pair). When you call this function elsewhere, you unpack all three: `kb_chunks, kb_sources, kb_distances = search_knowledge_base(...)`.

```python
def generate_response(issue_description, kb_chunks, kb_sources, kb_distances, ticket_info=None):
    has_good_kb_match = len(kb_distances) > 0 and kb_distances[0] < 1.0
```
- This line is the **decision logic** — the heart of "agentic" behavior. It's a simple rule: "if the closest chunk's distance is under 1.0, treat this as a confident match."
- `len(kb_distances) > 0` is a safety check — if for some reason no results came back at all, this avoids trying to check `kb_distances[0]` on an empty list, which would crash with an "index out of range" error.
- `and` combines two conditions — **both** must be true for `has_good_kb_match` to be `True`.

```python
    ticket_context = ""
    if ticket_info and "error" not in ticket_info:
        ticket_context = f"\n\nEXISTING TICKET FOUND:\n{json.dumps(ticket_info, indent=2)}"
```
- `if ticket_info and "error" not in ticket_info:` — this checks two things: first, that `ticket_info` isn't `None` (i.e., a ticket ID was actually provided), and second, that the result wasn't an error dictionary (remember, your `get_ticket_status` function returns `{"error": "..."}` for a not-found ticket). Only if both checks pass do we include the ticket info in the prompt.
- This is a good example of **defensive coding** — anticipating that a function might not always return what you expect, and handling that gracefully instead of assuming success.

```python
    if has_good_kb_match:
        instruction = "A relevant fix was found..."
    else:
        instruction = "No confident match was found..."
```
- This is the actual **branching** — the AI's instructions change entirely depending on the decision made earlier. This is what makes the difference between a "reply" output and an "escalation" output; the underlying LLM call is the same, only the prompt content changes.

```python
def handle_issue(issue_description, related_ticket_id=None):
    ...
    kb_chunks, kb_sources, kb_distances = search_knowledge_base(issue_description)
    ...
    if related_ticket_id:
        ticket_info = check_existing_ticket(related_ticket_id)
    ...
    response_text, was_fix_found = generate_response(...)
```
- This function is the **orchestrator** — notice it doesn't do any of the actual work itself; it just calls other functions in the right order and passes results between them. This pattern (a top-level function coordinating smaller specialized functions) is exactly what "agent orchestration" means in practice, even without a framework.
- `related_ticket_id=None` as a default parameter means this function works fine whether or not a ticket ID is provided — this is why Scenario 1 and Scenario 3 in your test (no ticket ID) worked the same way as Scenario 2 (with a ticket ID).

---

## Script 2: `app.py` (Streamlit)

### What's New Here
Streamlit is a library that turns plain Python functions into an interactive web page — no HTML/JavaScript required.

### Code Explained

```python
import streamlit as st

st.set_page_config(page_title="Oracle EBS Support Agent", page_icon="🛠️")
st.title("🛠️ Oracle EBS Multi-Step Support Agent")
```
- `st` is the conventional short name everyone uses for the `streamlit` library.
- Every `st.something(...)` call renders something visually on the web page — `st.title()` renders a big heading, `st.set_page_config()` sets the browser tab's title and icon.

```python
issue_description = st.text_area("Describe the issue:", height=100)
ticket_id = st.text_input("Related ticket ID (optional):")
```
- `st.text_area()` renders a multi-line text box on the page, and — this is the key idea — **whatever the user types gets returned directly as the value of `issue_description`**. There's no separate "read the input" step like `input()` in a terminal script; Streamlit handles that automatically every time the page updates.
- `st.text_input()` is the same idea, but a single-line box.

```python
if st.button("Process Issue"):
```
- `st.button(...)` renders a clickable button. Here's the important Streamlit-specific behavior to understand: **this line runs from the top every single time the page updates** (like whenever a button is clicked or text is typed). `st.button()` returns `True` only in the exact instant it was just clicked, and `False` otherwise — that's why we wrap the actual processing logic inside `if st.button(...):`, so it only runs when the button is actually pressed.

```python
with st.spinner("Searching knowledge base..."):
    kb_chunks, kb_sources, kb_distances = search_knowledge_base(issue_description)
```
- `with st.spinner("..."):` shows a little loading spinner with that message while the indented code runs — good UX practice so the user knows something is happening during the (sometimes several-second) wait for an API response.

```python
if was_fix_found:
    st.success("✅ Fix found — reply drafted")
else:
    st.error("⚠️ No confident fix found — escalation drafted")
```
- `st.success()` and `st.error()` render colored notification boxes (green and red respectively) — purely visual feedback tied to the same `has_good_kb_match` / `was_fix_found` logic you already built in the backend script. Notice the **frontend (this file) contains zero new decision logic** — it just calls your existing functions and displays the results nicely. This separation (logic in one file, display in another) is good practice.

---

## Quiz — Day 11-13

1. Why does `search_knowledge_base` return three values instead of one combined value?
2. What does the `and` in `len(kb_distances) > 0 and kb_distances[0] < 1.0` protect against?
3. What's the difference between what `generate_response` decides and what it actually does with that decision?
4. In Streamlit, why do we wrap logic inside `if st.button("Process Issue"):` instead of just running it directly?
5. What does `with st.spinner(...):` do, and why is it good UX?
6. True or False: `app.py` contains its own copy of the reply-vs-escalation decision logic.

---

# DAY 15 (BONUS): `langgraph_agent.py`

## The Big Shift in Thinking

In `multi_step_agent.py`, one function (`handle_issue`) called other functions directly, in a fixed sequence you wrote out by hand. In LangGraph, you instead **describe the workflow as data** (a graph of nodes and edges) and let the framework handle running it in the right order. This is a more declarative style — you say *what* the steps and connections are, not *how* to execute them step by step.

### Code Explained

```python
from typing import TypedDict, Optional

class AgentState(TypedDict):
    issue_description: str
    ticket_id: Optional[str]
    kb_chunks: list
    ...
```
- `TypedDict` is a way of defining exactly what fields a dictionary should have, and what type each one should be — like a blueprint for your state dictionary. `AgentState` isn't a real dictionary itself; it's a *template* that tells LangGraph (and you) what shape the data flowing through the graph will take.
- `Optional[str]` means "this field is either a string, or it's allowed to be `None`" — this matters for `ticket_id`, since not every issue has a related ticket.
- This whole class exists purely for clarity and safety — it's LangGraph's way of formalizing what used to just be loose function parameters in Project 4.

```python
def search_kb_node(state: AgentState) -> AgentState:
    results = collection.query(...)
    state["kb_chunks"] = results["documents"][0]
    ...
    return state
```
- Every **node** in LangGraph follows this same pattern: it's a function that takes the current `state`, updates parts of it, and returns the updated `state`. This is fundamentally different from Project 4's functions, which each returned separate, individual values — here, everything flows through one shared object.
- `state: AgentState` and `-> AgentState` are **type hints** — they don't change how the code runs, but they document (for you and for tools like your code editor) what type of thing goes in and comes out, catching mistakes early.

```python
def route_after_decision(state: AgentState) -> str:
    if state["has_good_match"]:
        return "draft_reply"
    else:
        return "draft_escalation"
```
- This function doesn't do any actual work — it just looks at the current state and returns the **name** of which node should run next, as a string. This is what LangGraph calls a "conditional edge function" — it's the graph equivalent of the `if has_good_kb_match:` branch from Project 4, just expressed as routing logic rather than inline branching.

```python
graph = StateGraph(AgentState)

graph.add_node("search_kb", search_kb_node)
graph.add_node("check_ticket", check_ticket_node)
...
```
- `StateGraph(AgentState)` creates a new, empty graph, and tells it what shape of state will flow through it (using the `AgentState` blueprint from earlier).
- `graph.add_node("search_kb", search_kb_node)` registers a node: the first argument is just a **name/label** (a string you choose), and the second is the actual function that runs when this node executes. The name and the function don't have to match, though keeping them consistent (as we did) makes the code easier to follow.

```python
graph.set_entry_point("search_kb")
graph.add_edge("search_kb", "check_ticket")
graph.add_edge("check_ticket", "decide")
```
- `set_entry_point(...)` tells the graph which node runs first when you start it.
- `add_edge("search_kb", "check_ticket")` is a **fixed connection** — it means "after search_kb finishes, always run check_ticket next," with no branching or conditions involved.

```python
graph.add_conditional_edges(
    "decide",
    route_after_decision,
    {
        "draft_reply": "draft_reply",
        "draft_escalation": "draft_escalation",
    }
)
```
- This is the branching equivalent of `add_edge`. It says: "after the `decide` node runs, call `route_after_decision` to figure out what string comes back, then look that string up in this dictionary to know which node to actually go to next."
- The dictionary `{"draft_reply": "draft_reply", ...}` looks redundant here (the keys and values match), but technically it's mapping "the string my routing function returns" → "the actual node name to jump to" — they just happen to be named the same in our case for clarity.

```python
graph.add_edge("draft_reply", END)
graph.add_edge("draft_escalation", END)
```
- `END` is a special built-in marker from LangGraph meaning "the workflow is finished here." Both possible final nodes (reply or escalation) need their own edge to `END`, since either one could be the last step depending on which path was taken.

```python
app = graph.compile()
```
- `compile()` finalizes the graph structure into something that can actually be run. Think of everything before this line as *drafting the blueprint*, and this line as *turning the blueprint into a working machine*.

```python
result = app.invoke(initial_state)
```
- `app.invoke(...)` is what actually **runs** the whole graph from start to finish, starting with `initial_state` and passing the (continuously updated) state through each node according to the edges you defined, until it hits `END`.
- Compare this to Project 4, where you had to manually write out the sequence of function calls (`search_knowledge_base(...)`, then `check_existing_ticket(...)`, then `generate_response(...)`) — here, that entire sequencing is handled automatically based on the graph structure you built.

---

## Quiz — Day 15 (LangGraph)

7. What is `AgentState`, and how is it different from the separate return values used in `multi_step_agent.py`?
8. What does every LangGraph "node" function have in common, structurally?
9. What's the difference between `graph.add_edge(...)` and `graph.add_conditional_edges(...)`?
10. What does `route_after_decision` actually return — a full node, or something else? Explain.
11. What does `graph.compile()` do, and why is it a separate step from defining the nodes and edges?
12. In Project 4, branching (reply vs. escalation) was expressed as `if has_good_kb_match: ... else: ...` inside one function. How is that same branching expressed in the LangGraph version?
13. If you wanted to add a brand new 5th step to this workflow (e.g., "log the interaction to a file"), would you need to rewrite existing node functions, or just add something new? Explain why.

---

# ANSWER KEY

**Day 11-13**
1. Because the calling code needs all three pieces of information (the text chunks, which files they came from, and how relevant each one is) to make later decisions — bundling them as one combined value would make it harder to work with each piece individually.
2. It protects against trying to access `kb_distances[0]` when the list might be empty (no search results at all), which would otherwise cause an "index out of range" crash. Python's `and` short-circuits — if the first condition (`len > 0`) is false, it never even evaluates the second one.
3. `generate_response` **decides** whether there's a confident match (`has_good_kb_match`), and based on that decision, it **changes the instruction text** sent to the LLM — the decision and the action are two distinct steps happening in the same function.
4. Because `st.button(...)` returns `True` only in the exact moment it's clicked; without the `if`, the code inside would either run unconditionally on every page load, or Streamlit's structure wouldn't make sense — wrapping it in `if` ensures the (potentially slow, API-calling) logic only runs when the user explicitly requests it.
5. It shows a visual loading indicator with a custom message while the wrapped code executes, so the user understands the app is actively working (e.g., waiting on an API call) rather than appearing frozen or broken.
6. False — `app.py` has no decision logic of its own; it simply calls the same functions from `multi_step_agent.py` and displays whatever they return. The logic lives in one place only.

**Day 15**
7. `AgentState` is a single, structured dictionary type that holds *all* the data for the whole workflow in one place, and it flows through every node, getting updated along the way. In `multi_step_agent.py`, data was instead passed around as separate individual function parameters and return values, which had to be manually threaded from one function call to the next.
8. Every node function takes the current `state` as input, modifies or adds some fields to it, and returns the (updated) `state` — this consistent shape is what lets LangGraph chain any nodes together generically, regardless of what each one actually does internally.
9. `add_edge(...)` creates a fixed, unconditional connection — node B always runs after node A, no exceptions. `add_conditional_edges(...)` introduces branching — after a node runs, a separate routing function decides which of several possible next nodes actually gets executed, based on the current state.
10. It returns a **string** — the *name* of the next node to run (e.g., `"draft_reply"`), not the node/function itself. LangGraph then uses that string to look up which actual node to jump to next.
11. `compile()` converts the graph's *definition* (all the nodes and edges you've registered) into an executable object that can actually process a workflow. It's a separate step because you typically want to finish fully defining the structure of the graph before "locking it in" to run — trying to run a graph that isn't fully built yet wouldn't make sense.
12. Instead of an `if/else` inside a single function, it's expressed as: a `decide` node that sets `has_good_match` in the state, paired with a conditional edge (`route_after_decision`) that inspects that state value and routes execution to either the `draft_reply` node or the `draft_escalation` node — the same logical branch, just represented as a graph structure instead of inline code branching.
13. You'd just need to **add** something new: write a new node function (e.g., `log_interaction_node`), register it with `graph.add_node(...)`, and add an edge connecting it into the flow (e.g., after `draft_reply` and `draft_escalation`, before `END`). You would NOT need to rewrite the existing node functions at all — this is exactly the extensibility advantage of the graph structure over nested if/else logic, where adding a new step often means restructuring existing code.

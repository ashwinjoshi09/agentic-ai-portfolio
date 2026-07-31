# Day 8-10 — Code Review & Self-Test: Tool-Calling Agent

Same format — read, then quiz yourself before checking the answer key.

---

## Script 1: `ticket_functions.py`

### What It Does
A plain Python function that looks up a ticket in a mock "database" (a JSON file) and returns its details.

### Code Explained

```python
def get_ticket_status(ticket_id):
    with open("tickets_db.json", "r") as f:
        tickets = json.load(f)
```
- `open("tickets_db.json", "r")` opens the file in **read mode** (`"r"`) — as opposed to `"w"` (write) which we used in Project 1 to *create* a file. Read mode just lets you look at what's already there.
- `json.load(f)` reads the file's raw text and converts it into a Python **dictionary** — this is the reverse of `json.dump()`, which you used earlier to *write* Python data into JSON.

```python
    ticket_id = str(ticket_id)
```
- This forces `ticket_id` to be a string, even if it was passed in as a number (like `4521` instead of `"4521"`). This matters because JSON dictionary keys are always strings — if we skipped this and someone passed a plain number, the lookup would fail even for a valid ticket.

```python
    if ticket_id in tickets:
        return tickets[ticket_id]
    else:
        return {"error": f"Ticket {ticket_id} not found"}
```
- `if ticket_id in tickets:` checks whether that key exists in the dictionary at all — this is what let us gracefully handle ticket 9999 instead of crashing.
- Notice both branches `return` a dictionary — this keeps the function's output **consistent and predictable**, which matters a lot once the AI model starts relying on it (a function that sometimes returns a dictionary and sometimes returns plain text would confuse things downstream).

---

## Script 2: `action_agent.py` — The Core Tool-Calling Mechanism

### The Big Idea First
Unlike Projects 1 and 2, where you just sent a prompt and got text back, this script lets the model **request that your code run a function**, then continues the conversation once it has the result. This is a back-and-forth, multi-step exchange — not a single request/response.

### Code Explained

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_ticket_status",
            "description": "Get the current status...",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "The ticket ID number, e.g. '4521'"
                    }
                },
                "required": ["ticket_id"]
            }
        }
    }
]
```
- This entire block is **not code that runs** — it's a description, written as a dictionary, that tells the AI model "here is a tool you're allowed to use, here's its name, here's what it does, and here's exactly what information you need to provide to use it."
- Think of it like a menu you hand the model: "Here's what's available. If you want it, ask for it in this exact format."
- `"required": ["ticket_id"]` tells the model this piece of information is mandatory — it can't call the function without providing it.

```python
available_functions = {
    "get_ticket_status": get_ticket_status
}
```
- This is a dictionary that maps a **name** (a string, `"get_ticket_status"`) to the **actual function itself** (no parentheses — we're referring to the function as an object, not calling it yet).
- Why do we need this? Because the AI model can only communicate in text — when it "requests" a tool call, it sends back the *name* of the function as a string. Your code needs a way to turn that string back into a real, callable function — that's exactly what this dictionary does.

```python
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=messages,
    tools=tools,
)
response_message = response.choices[0].message
```
- Notice the new `tools=tools` argument — this is what actually hands your tool menu to the model. Without it, the model has no idea any tools exist at all.

```python
if response_message.tool_calls:
    messages.append(response_message)
```
- `response_message.tool_calls` will be empty/falsy if the model just answered normally, or contain data if the model decided it needs to call a tool.
- `messages.append(response_message)` adds the model's own tool request into the conversation history — this matters because in Step 5, we send the *entire* conversation back to the model, and it needs to "remember" that it asked for this tool call in the first place.

```python
for tool_call in response_message.tool_calls:
    function_name = tool_call.function.name
    function_args = json.loads(tool_call.function.arguments)
```
- A model could technically request multiple tool calls at once, which is why this loops through `tool_calls` (plural) even though we only have one tool defined.
- `tool_call.function.name` is a string like `"get_ticket_status"` — this is what we look up in our `available_functions` dictionary.
- `tool_call.function.arguments` comes back from the model as a **JSON string** (text that *looks* like `{"ticket_id": "4521"}` but isn't a real Python dictionary yet) — so `json.loads()` converts it into an actual dictionary we can use.

```python
function_to_call = available_functions[function_name]
function_result = function_to_call(**function_args)
```
- `available_functions[function_name]` looks up the actual function using the name string — this is the payoff of that dictionary we built earlier.
- `function_to_call(**function_args)` actually **calls** the function now. The `**` here is called **dictionary unpacking as arguments** — if `function_args` is `{"ticket_id": "4521"}`, then `**function_args` effectively becomes `ticket_id="4521"` when calling the function. This works because our function's parameter is literally named `ticket_id`, matching the key in the dictionary.

```python
messages.append({
    "role": "tool",
    "tool_call_id": tool_call.id,
    "name": function_name,
    "content": json.dumps(function_result)
})
```
- We add a **new type of message** to the conversation — `"role": "tool"` — this tells the model "here's the result of the tool you asked for."
- `"tool_call_id": tool_call.id` links this result back to the *specific* tool call request that triggered it (important if multiple tools were called at once).
- `json.dumps(function_result)` converts our Python dictionary result back into a JSON string, because messages sent to the model need to be text, not raw Python objects.

```python
second_response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=messages,
)
return second_response.choices[0].message.content
```
- This is the **second, separate API call** — notice there's no `tools=tools` this time, since we don't need the model to call anything else; we just want it to look at the tool's result (now sitting in `messages`) and generate a normal, human-readable final answer.
- This two-call pattern — "ask, get tool request, run tool, ask again with the result" — is the fundamental loop behind almost every AI agent that takes real actions.

---

## Understanding the Errors You Hit

### The `brave_search` Hallucination
The model tried to invoke a tool called `brave_search` that was **never included** in your `tools` list. This happened because Llama models are trained on huge amounts of text describing general AI-agent behavior, including references to common tools like web search — so sometimes it "remembers" that pattern and reaches for a tool that isn't actually available in *this* specific conversation. Adding an explicit **system message** telling it "you only have ONE tool, don't invent others" fixed this, because system messages carry more behavioral weight than the user's question alone.

### The Ticket 9999 Formatting Failure
This wasn't your code's fault — it was the model itself generating a **malformed internal function-call format** when it tried to describe calling `get_ticket_status` for a ticket ID that (in the model's "reasoning") might not exist. Groq's API validates this formatting before it ever reaches your Python code, and rejected it as invalid. This is a known reliability gap with open-source models compared to top-tier commercial ones — worth noting honestly in your README rather than hiding it.

---

# QUIZ — Day 8-10

### `ticket_functions.py`
1. What's the difference between opening a file with `"r"` vs `"w"`?
2. Why do we convert `ticket_id` to a string with `str(ticket_id)` before checking it?
3. Why is it good practice for both the "found" and "not found" branches to return the same *type* of thing (a dictionary)?

### `action_agent.py`
4. What is the `tools` list — is it code that runs, or something else? Explain in your own words.
5. What problem does the `available_functions` dictionary solve?
6. Why does the code use `if response_message.tool_calls:` instead of just always assuming a tool was called?
7. What does `tool_call.function.arguments` look like when it first comes back from the model, and what do we do to it before using it?
8. Explain what `**function_args` actually does when calling `function_to_call(**function_args)`.
9. Why do we need a **second** API call (`second_response`) instead of just using the result of the first one directly?
10. What real-world problem did the `brave_search` incident reveal about open-source models, and how did we fix it?
11. In the ticket 9999 case, was the error happening in your Python code, in Groq's servers, or somewhere else? Explain.

---

# ANSWER KEY

**`ticket_functions.py`**
1. `"r"` opens a file to read its existing contents; `"w"` opens a file to write new contents, creating it if it doesn't exist or overwriting it if it does.
2. Because JSON dictionary keys are always stored as strings — if someone passed in a plain number like `4521` instead of `"4521"`, the lookup would silently fail to match, even though the ticket exists.
3. Consistency makes the function predictable and safe to use elsewhere in your code (and safe for the AI model to rely on) — if sometimes it returned a dictionary and other times plain text, anything built on top of this function would need extra logic just to handle the unpredictability.

**`action_agent.py`**
4. It's **not executable code** — it's a structured description (written as a Python dictionary) that gets sent to the AI model, telling it what tools exist, what they do, and what input they need. It doesn't "do" anything by itself; it's information the model reads.
5. It solves the problem of converting a **text name** (like the string `"get_ticket_status"`, which is all the model can send back) into an **actual callable Python function** your code can execute — text and executable code are different things, and this dictionary bridges them.
6. Because the model might just answer directly without needing any tool at all (like the "capital of France" question) — checking this first avoids trying to process tool calls that don't exist, which would cause an error.
7. It comes back as a **JSON-formatted string** (text that looks like `{"ticket_id": "4521"}` but is not yet a usable Python object). `json.loads()` converts it into an actual Python dictionary so we can access its values normally.
8. It "unpacks" the dictionary's key-value pairs into named arguments for the function call — so `{"ticket_id": "4521"}` becomes equivalent to writing `function_to_call(ticket_id="4521")` directly. This works because the dictionary's key names match the function's actual parameter names.
9. The first API call only gets you the model's *decision* to use a tool — it hasn't seen the tool's actual result yet. The second call feeds that result back in, so the model can generate a final, informed, natural-language answer that actually reflects the real data.
10. It revealed that open-source models can sometimes "hallucinate" tools that were never actually provided to them, based on general training patterns rather than the specific tools available in that conversation. It was fixed with an explicit system message clearly restricting which tool(s) the model is allowed to use.
11. The error originated inside the model's own generation — it produced a malformed internal representation of the function call, and Groq's API layer caught and rejected that malformed request before it ever reached your Python code. So it wasn't a bug in `ticket_functions.py` or `action_agent.py` — it was a model reliability issue, one your `try/except` fallback was specifically added to handle gracefully.

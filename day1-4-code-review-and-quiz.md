# Day-Wise Code Review & Self-Test (Days 1-4)

Read the explanation for each day, then try the quiz **without looking back** at the code. Answers are at the very bottom — no peeking until you've attempted all questions for that day.

---

# DAY 1 — Environment Setup + First API Call

### What You Built
A tiny script (`test.py`) that sends a message to an AI model over the internet and prints the reply.

### Code Explained Like You're New to This

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
```

- `import` brings in pre-written code (called a **library** or **package**) so you don't have to write everything from scratch. Think of it like `import` = "borrow this toolbox."
- `os` is a built-in Python library for talking to your operating system — we use it to read environment variables (like your secret key).
- `dotenv` is a small library that reads your `.env` file.
- `openai` is the library we use as a "connector" — even though we're calling Groq, Groq speaks the same language as OpenAI's API, so this same tool works.

```python
load_dotenv()
```
This one line reads your `.env` file and makes anything inside it (like `GROQ_API_KEY=gsk_...`) available to your script — without this, your script wouldn't know your key exists.

```python
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)
```
- `client` is a Python **object** — think of it as "the connection" to Groq's servers. You'll use `client` any time you want to send a request.
- `base_url` tells it *which* company's servers to talk to (Groq's, not OpenAI's).
- `os.getenv("GROQ_API_KEY")` reaches into what `load_dotenv()` loaded and grabs your actual key value, without you ever typing the real key into the code.

```python
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Say hello..."}]
)
```
- This is the actual request. `client.chat.completions.create(...)` means "hey client, create a chat completion (a reply) for me."
- `model=` tells it which AI model to use.
- `messages=[...]` is a list containing your message. Each message is a Python **dictionary** (the `{ }` with `key: value` pairs) — `"role": "user"` means "this message is from the human," and `"content"` is what you actually said.

```python
print(response.choices[0].message.content)
```
- The response comes back as a structured object, not just plain text.
- `response.choices` is a list of possible replies (usually just one, at position `0`).
- `.message.content` drills down into that reply to get the actual text.

### Day 1 Quiz

1. What does `load_dotenv()` actually do?
2. Why do we store the API key in a `.env` file instead of typing it directly into `test.py`?
3. In `messages=[{"role": "user", "content": "..."}]`, what does `"role"` represent?
4. What is `client` in plain English — what does it represent?
5. True or False: `base_url` determines which AI *model* you're using.

---

# DAY 2 — Python Fundamentals + Sample Tickets File

### What You Built
A separate file (`tickets.py`) holding a **list** of sample support tickets as plain text.

### Code Explained

```python
tickets = [
    "User cannot generate AP invoice...",
    "GL period close is stuck...",
    ...
]
```
- `tickets` is a **variable** — a named container holding a value.
- The `[ ]` brackets mean this is a **list** — an ordered collection of items. Each item here is a **string** (text wrapped in quotes).
- Lists let you store many related things under one name, and loop through them later (which is exactly what we did in Day 3).

### Why a Separate File?
Instead of cramming your ticket data directly inside `ticket_classifier.py`, you put it in its own file and then did:
```python
from tickets import tickets
```
This means: "go into `tickets.py` and pull out the variable called `tickets`." Keeping data separate from logic (the code that *does* things) is a good habit — it makes both files easier to read and edit independently.

### Day 2 Quiz

1. What Python data structure is `tickets` — a string, a list, or a dictionary?
2. What does `from tickets import tickets` do?
3. Why might a developer choose to keep sample data in its own file rather than inside the main script?
4. If you wanted to add an 11th ticket, what exact syntax change would you make to `tickets.py`?

---

# DAY 3 — Building the Ticket Classifier

### What You Built
A function that takes one ticket, sends it to the AI with instructions on how to classify it, and returns the result.

### Code Explained

```python
def classify_ticket(ticket_text):
    ...
    return response.choices[0].message.content
```
- `def` means "define a function" — a reusable block of code you can call by name whenever you need it, instead of copy-pasting the same logic repeatedly.
- `ticket_text` is a **parameter** — a placeholder for whatever ticket you pass in when you *call* the function later.
- `return` sends a value back out of the function so you can use it elsewhere.

```python
prompt = f"""Classify this Oracle EBS support ticket...
Ticket: "{ticket_text}"
..."""
```
- The `f"""..."""` is an **f-string** — the `f` at the front lets you insert variable values directly into text using `{curly braces}`. So `{ticket_text}` gets replaced with the actual ticket content when this line runs.
- The triple quotes `"""` let a string span multiple lines, which is useful for writing longer instructions (this is called a **prompt** — the instructions you give the AI).

```python
for i, ticket in enumerate(tickets):
    print(f"\n--- Ticket {i+1} ---")
    result = classify_ticket(ticket)
```
- `for ... in ...` is a **loop** — it repeats the indented code once for every item in `tickets`.
- `enumerate(tickets)` gives you both the **position** (`i`, starting at 0) and the **item** (`ticket`) at the same time — that's why we can print "Ticket 1", "Ticket 2", etc. by doing `i+1`.
- Each time through the loop, `classify_ticket(ticket)` is *called* with the current ticket, and whatever it `return`s gets stored in `result`.

### Day 3 Quiz

1. What's the difference between *defining* a function (`def classify_ticket(...)`) and *calling* it (`classify_ticket(ticket)`)?
2. In `f"Ticket {i+1}"`, why do we write `i+1` instead of just `i`?
3. What does `enumerate()` give you that a plain `for ticket in tickets:` loop wouldn't?
4. What is a "prompt" in the context of this project?

---

# DAY 4 — Error Handling, Saving Results, Cleaning Output

### What You Built
Upgraded the classifier to handle messy AI output, save results properly, and not crash on errors.

### Code Explained

```python
def clean_json_response(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    return text.strip()
```
- `.strip()` removes extra blank spaces/newlines from the start and end of text.
- `.startswith("```")` checks: does this text begin with three backticks? (That's the markdown code fence the AI sometimes adds even when told not to.)
- `.split("\n", 1)` breaks the text into pieces at the first line break, and `[1]` grabs everything *after* that first line (i.e., skips the ` ```json ` line itself).
- `.rsplit("```", 1)[0]` does the same thing from the *right* side, to remove the closing ` ``` ` fence.
- This whole function exists because AI models don't always follow instructions perfectly — this is normal, and cleaning/validating AI output is a real, permanent part of working with these models.

```python
try:
    return json.loads(cleaned)
except json.JSONDecodeError:
    print(f"  WARNING: ...")
    return None
```
- `try / except` is Python's way of saying "attempt this, and if it fails, don't crash — do something else instead."
- `json.loads(cleaned)` converts a JSON-formatted **string** into an actual Python **dictionary** you can work with (access fields like `result["priority"]`).
- If the text isn't valid JSON (the AI messed up formatting), `JSONDecodeError` is raised, we catch it, print a warning, and return `None` instead of crashing the whole script.

```python
results = []
for i, ticket in enumerate(tickets):
    classification = classify_ticket(ticket)
    if classification:
        results.append({
            "ticket_id": i + 1,
            "original_text": ticket,
            **classification
        })
```
- `results = []` starts an empty list to collect all successful classifications.
- `if classification:` skips appending anything if `classify_ticket` returned `None` (i.e., it failed).
- `results.append({...})` adds a new dictionary to the list.
- `**classification` is called **dictionary unpacking** — it takes all the key-value pairs already inside `classification` (category, module, priority, etc.) and merges them into this new dictionary, so you don't have to type out each field manually.

```python
with open("classified_tickets.json", "w") as f:
    json.dump(results, f, indent=2)
```
- `open("classified_tickets.json", "w")` opens (or creates) a file in **write mode** (`"w"`).
- `with ... as f:` is a safe pattern that automatically closes the file when you're done with it, even if something goes wrong.
- `json.dump(results, f, indent=2)` converts your Python list of dictionaries into proper JSON text and writes it into the file, with `indent=2` making it nicely formatted/readable rather than one giant unreadable line.

### Day 4 Quiz

1. Why does the AI sometimes wrap its response in ` ```json ` even when the prompt says not to?
2. What's the purpose of `try / except` in `classify_ticket`?
3. What does `json.loads()` do, and how is it different from `json.dump()`?
4. What does `**classification` do inside the `results.append({...})` line?
5. Why do we use `with open(...) as f:` instead of just `f = open(...)`?

---

# ANSWER KEY

**Day 1**
1. It reads the `.env` file and loads its contents (like `GROQ_API_KEY=...`) so your Python code can access them via `os.getenv()`.
2. Keeping secrets out of your actual code means you won't accidentally share your key if you post the code publicly (e.g., on GitHub) — the `.env` file is meant to stay private and never get uploaded.
3. It identifies who is "speaking" in the conversation — `"user"` means it's your message, as opposed to `"assistant"` (the AI's past replies) or `"system"` (background instructions).
4. `client` represents your connection/session to the AI provider's servers — everything you ask the AI to do goes through it.
5. False — `base_url` determines *which company's servers* you're sending requests to (Groq vs. Anthropic vs. OpenAI); `model=` determines which specific AI model runs your request.

**Day 2**
1. A list (indicated by the square brackets `[ ]`, containing multiple string items).
2. It imports the variable named `tickets` from the file `tickets.py`, making that data available in the current script.
3. It separates data from logic, making each file easier to read, test, and update independently — you can add/edit tickets without touching your AI logic at all.
4. Add a comma after the last existing ticket's closing quote, then add a new line with a new string in quotes, e.g. `"Another new ticket here",`

**Day 3**
1. *Defining* creates the function's blueprint (what it will do, written once). *Calling* actually runs it with specific input values — you can call the same function many times with different inputs.
2. Because `i` starts counting from 0 (so the first ticket is `i=0`), but humans naturally expect the first item to be labeled "1" — so we add 1 just for display purposes.
3. It gives you both the index/position (`i`) and the item itself (`ticket`) in the same loop, without needing to track a separate counter manually.
4. A prompt is the block of instructions/text you send to the AI telling it what to do and how to format its response.

**Day 4**
1. Because open-source models like Llama are trained on lots of text that includes markdown-formatted code blocks, and they tend to default to that formatting habit for anything that looks like code/JSON, even when explicitly told not to — this is a known imperfection in following instructions precisely.
2. It lets your program attempt something that might fail (parsing potentially malformed JSON) without the entire script crashing — instead it handles the failure gracefully and continues.
3. `json.loads()` converts JSON-formatted *text* into a Python object (dictionary/list) you can work with. `json.dump()` does the reverse — it converts a Python object into JSON text and writes it directly into a file.
4. It "unpacks" all the key-value pairs from the `classification` dictionary (category, module, priority, summary, confidence_score) directly into the new dictionary being created, so you don't have to list each field manually.
5. The `with` pattern automatically and safely closes the file when you're done, even if an error happens partway through — using plain `open()` risks leaving the file open if something goes wrong, which can cause data corruption or file-lock issues.

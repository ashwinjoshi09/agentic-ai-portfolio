# Day 5 — Code Review & Self-Test: Building the RAG Bot

Same format as before — read the explanation, then quiz yourself before checking the answer key at the bottom.

---

## Script 1: `build_knowledge_base.py`

### What It Does
Reads your `.txt` files, breaks them into chunks, and stores them in a vector database (Chroma) so they can be searched by meaning later.

### Code Explained

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
```
- `PersistentClient` means Chroma will **save its data to disk** (in a folder called `chroma_db`), so it survives even after you close your script — as opposed to storing everything only in memory, which would disappear the moment the program ends.
- `path="./chroma_db"` tells it exactly where to save that folder (right next to your script).

```python
collection = client.get_or_create_collection(name="oracle_ebs_docs")
```
- A **collection** in Chroma is like a table in a regular database — a named group of related data.
- `get_or_create_collection` means: if this collection already exists (from a previous run), reuse it; if not, make a new one. This is why running the script twice won't cause errors.

```python
def chunk_text(text, chunk_size=500):
    paragraphs = text.split("\n\n")
    ...
```
- `chunk_size=500` is a **default parameter** — if you call `chunk_text(text)` without specifying a size, it automatically uses 500. You could override it with `chunk_text(text, chunk_size=1000)` if you wanted bigger chunks.
- `text.split("\n\n")` breaks the document into a list of paragraphs, splitting wherever there's a blank line (`\n\n` = two newline characters in a row).
- The rest of the function loops through paragraphs and groups them together until adding another would exceed `chunk_size` characters — that's why your 3 files (each with 2 paragraphs) became 6 chunks: each paragraph stayed roughly its own chunk since they were already under 500 characters each.

```python
for filename in os.listdir(docs_folder):
    if filename.endswith(".txt"):
```
- `os.listdir(docs_folder)` returns a list of every file/folder name inside `docs/`.
- `.endswith(".txt")` filters that list down to only text files, ignoring anything else that might be in there (like a stray `.DS_Store` file on Mac, for instance).

```python
collection.add(
    documents=all_chunks,
    ids=all_ids,
    metadatas=all_metadatas
)
```
- `.add()` is the command that actually stores everything in the vector database.
- `documents` = the actual text chunks
- `ids` = a unique label for each chunk (Chroma requires every entry to have one, like a primary key)
- `metadatas` = extra info attached to each chunk — here, which file it came from, which is how we later know to say "this answer came from gl_period_close.txt"
- **Behind the scenes:** Chroma automatically converts each chunk's text into an embedding (a list of numbers representing meaning) before storing it — that's the "AI" part of vector databases, and it's why the ONNX model had to download the first time you ran this.

---

## Script 2: `test_retrieval.py`

### What It Does
Lets you search the vector database with a plain-English question and see which chunks come back as the closest matches.

### Code Explained

```python
def search(question, n_results=3):
    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )
    return results
```
- `collection.query()` is the search function — it converts your question into an embedding (same process as before) and finds the chunks whose embeddings are mathematically *closest* to it.
- `query_texts=[question]` — notice it's wrapped in a list `[ ]`. Chroma is built to handle searching multiple questions at once, so it always expects a list, even if you're only asking one thing.
- `n_results=3` tells it to return the top 3 closest matches.

```python
for i, doc in enumerate(results["documents"][0]):
```
- `results` comes back as a dictionary containing several lists — `documents`, `metadatas`, `distances`, etc.
- The `[0]` here is because, again, Chroma expects you might search multiple questions at once — so `results["documents"]` is actually a *list of lists* (one list of matches per question). Since we only searched one question, we grab index `[0]` to get that one question's list of matched chunks.

```python
distance = results["distances"][0][i]
```
- **Distance** is a number representing how far apart two embeddings are mathematically. **Lower distance = more similar meaning.** This is why, in your output, the correct chunk for each question consistently had the lowest distance number.

---

## Script 3: `rag_bot.py`

### What It Does
Combines retrieval (Script 2) with the LLM (like your Project 1 classifier) to produce a real, grounded, natural-language answer.

### Code Explained

```python
def retrieve_context(question, n_results=3):
    results = collection.query(query_texts=[question], n_results=n_results)
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return chunks, sources
```
- This is basically Script 2's logic, wrapped into a reusable function that returns two things at once: the chunk text itself (`chunks`) and which file each one came from (`sources`).
- `return chunks, sources` — returning two values separated by a comma is called returning a **tuple**. When you call this function elsewhere, you write `chunks, sources = retrieve_context(...)` to "unpack" both values into two separate variables.
- `[m["source"] for m in results["metadatas"][0]]` is a **list comprehension** — a compact way of writing a loop that builds a new list. It's equivalent to writing:
  ```python
  sources = []
  for m in results["metadatas"][0]:
      sources.append(m["source"])
  ```
  Just shorter.

```python
def generate_answer(question, chunks, sources):
    context_text = "\n\n".join([f"[Source: {src}]\n{chunk}" for chunk, src in zip(chunks, sources)])
```
- `zip(chunks, sources)` pairs up each chunk with its matching source, position by position — so the first chunk pairs with the first source, second with second, and so on. Without `zip`, you'd have to manually track two separate lists with matching index numbers.
- The list comprehension here builds a formatted string for each chunk/source pair, like `[Source: gl_period_close.txt]\nA GL period that appears...`
- `"\n\n".join([...])` glues all those formatted strings together into one big block of text, with a blank line between each — this becomes the "evidence" we hand to the LLM.

```python
    prompt = f"""You are an Oracle EBS support assistant. Answer the question using ONLY the context provided below...
CONTEXT:
{context_text}
QUESTION: {question}
..."""
```
- This is the **grounding instruction** — explicitly telling the model "don't use your general knowledge, use *this* text" and "say so honestly if you don't know" — this second part matters a lot, because without it, models tend to guess confidently rather than admit uncertainty.

```python
if __name__ == "__main__":
    print("Oracle EBS Knowledge Assistant (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ")
        if question.lower() == "quit":
            break
        ask(question)
```
- `if __name__ == "__main__":` is a common Python pattern meaning "only run this part if this file is being run directly" (as opposed to being imported by another script). You'll see this constantly in real-world Python code.
- `while True:` creates an infinite loop — it'll keep running forever *unless* something inside it explicitly stops it.
- `input("...")` pauses the program and waits for you to type something and press Enter — that typed text becomes the value of `question`.
- `.lower()` converts text to lowercase, so typing "QUIT", "Quit", or "quit" all correctly trigger the exit — without it, only an exact-case match would work.
- `break` immediately exits the `while True:` loop when triggered — that's what actually stops the infinite loop when you type "quit".

---

# QUIZ — Day 5

### Script 1 (`build_knowledge_base.py`)
1. What's the difference between `PersistentClient` and storing data only in memory?
2. What does `get_or_create_collection` protect you from if you accidentally run the script twice?
3. Why did 3 files with 2 paragraphs each produce exactly 6 chunks, given `chunk_size=500`?
4. What extra information do we attach to each chunk via `metadatas`, and why does it matter later?

### Script 2 (`test_retrieval.py`)
5. In `results["documents"][0]`, what is the `[0]` actually for?
6. If Chunk A has a distance of 0.5 and Chunk B has a distance of 1.3 for the same question, which one is more relevant?
7. What does `collection.query()` do to your question before it can compare it to stored chunks?

### Script 3 (`rag_bot.py`)
8. What does `return chunks, sources` (returning two values) let you do when calling the function?
9. What is a list comprehension, and can you rewrite `[m["source"] for m in results["metadatas"][0]]` as a normal `for` loop?
10. What does `zip(chunks, sources)` actually do — describe it in your own words?
11. Why is it important that the prompt explicitly says "say so honestly if the context doesn't contain enough information"?
12. What does `if __name__ == "__main__":` mean, and why might it matter later when your project has multiple files that import each other?
13. What's the difference between `while True:` and `break` — what would happen if you removed the `break` line entirely?

---

# ANSWER KEY

**Script 1**
1. `PersistentClient` saves the database to disk (a folder), so the data survives after the script ends and can be reused later. In-memory storage would vanish the moment the program stopped running.
2. It prevents an error/duplicate collection from being created — if the collection already exists, it just reuses it instead of failing or making a conflicting second one.
3. Because each paragraph, individually, was already under 500 characters, so the chunking logic didn't need to merge or split further — each paragraph became roughly its own chunk (2 paragraphs × 3 files = 6 chunks).
4. We attach the `source` (filename) so that later, when the bot answers a question, it can tell you exactly which document the information came from — useful for trust and verification.

**Script 2**
5. Chroma's `query()` is built to handle multiple questions in a single call, so results are structured as "a list of results, one per question asked." Since we only asked one question, `[0]` grabs that single question's results.
6. Chunk A (distance 0.5) is more relevant — lower distance means the embeddings are mathematically closer, i.e., more similar in meaning.
7. It converts your question into an embedding (a list of numbers) using the same embedding model used to store the original chunks, so the two can be meaningfully compared.

**Script 3**
8. It lets you "unpack" both return values into two separate variables in one line, e.g. `chunks, sources = retrieve_context(...)`, rather than needing two separate function calls or a more awkward single combined return value.
9. A list comprehension is a compact one-line way to build a new list by looping through something. The equivalent loop:
   ```python
   sources = []
   for m in results["metadatas"][0]:
       sources.append(m["source"])
   ```
10. `zip()` takes two (or more) lists and pairs up their items by position — the 1st item of each list together, the 2nd item of each list together, and so on — so you can loop through both simultaneously instead of tracking index numbers manually.
11. Without that instruction, LLMs tend to fall back on their general training knowledge and guess an answer even when your specific documents don't cover it — which defeats the purpose of RAG (grounding answers in *your* data) and risks confidently wrong answers.
12. It means "only run this code if this specific file was run directly (not imported by another script)." This matters because later, when Project 4 imports functions from this file (like it will from Project 2 and 3), you don't want the interactive question-loop to start running automatically just because the file was imported — you only want the *functions* to be available.
13. `while True:` creates a loop that repeats forever by default. `break` is the command that exits it early when a condition is met (typing "quit"). Without `break`, the loop would never stop on its own — even typing "quit" would just get ignored and it would keep asking "Your question:" forever, requiring you to force-close the program (e.g., Ctrl+C) to escape it.

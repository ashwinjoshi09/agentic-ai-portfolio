import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Set up vector database connection
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="oracle_ebs_docs")

# Set up LLM connection
llm_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

def retrieve_context(question, n_results=3):
    """Search the vector database for relevant chunks."""
    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return chunks, sources

def generate_answer(question, chunks, sources):
    """Feed retrieved chunks + question to the LLM for a grounded answer."""
    context_text = "\n\n".join([f"[Source: {src}]\n{chunk}" for chunk, src in zip(chunks, sources)])

    prompt = f"""You are an Oracle EBS support assistant. Answer the question using ONLY the context provided below. If the context doesn't contain enough information to answer, say so honestly instead of guessing.

CONTEXT:
{context_text}

QUESTION: {question}

Provide a clear, helpful answer, and mention which source(s) you drew from."""

    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

def ask(question):
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print('='*60)

    chunks, sources = retrieve_context(question)
    answer = generate_answer(question, chunks, sources)

    print(f"\nANSWER:\n{answer}")

# Interactive loop - ask questions until you type 'quit'
if __name__ == "__main__":
    print("Oracle EBS Knowledge Assistant (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ")
        if question.lower() == "quit":
            break
        ask(question)
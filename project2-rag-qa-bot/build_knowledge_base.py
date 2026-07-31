import os
import chromadb

# Set up a persistent Chroma client (saves to disk, not just memory)
client = chromadb.PersistentClient(path="./chroma_db")

# Create (or get) a collection - think of this like a table in a database
collection = client.get_or_create_collection(name="oracle_ebs_docs")

def chunk_text(text, chunk_size=500):
    """Split text into rough chunks by character count, breaking at paragraph boundaries where possible."""
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

# Read all .txt files in the docs folder
docs_folder = "docs"
all_chunks = []
all_ids = []
all_metadatas = []

chunk_counter = 0
for filename in os.listdir(docs_folder):
    if filename.endswith(".txt"):
        filepath = os.path.join(docs_folder, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_ids.append(f"chunk_{chunk_counter}")
            all_metadatas.append({"source": filename})
            chunk_counter += 1

print(f"Created {len(all_chunks)} chunks from {docs_folder}/")

# Add everything to the collection (Chroma automatically creates embeddings for us)
collection.add(
    documents=all_chunks,
    ids=all_ids,
    metadatas=all_metadatas
)

print(f"Successfully stored {len(all_chunks)} chunks in the vector database.")


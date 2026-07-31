import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="oracle_ebs_docs")

def search(question, n_results=3):
    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )
    return results

# Test with a few questions
test_questions = [
    "Why is my GL period close stuck?",
    "What causes duplicate suppliers in AP?",
    "How do I fix a hung concurrent program?",
]

for question in test_questions:
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print('='*60)

    results = search(question)

    for i, doc in enumerate(results["documents"][0]):
        source = results["metadatas"][0][i]["source"]
        distance = results["distances"][0][i]
        print(f"\n--- Match {i+1} (from {source}, distance: {distance:.3f}) ---")
        print(doc[:200] + "...")
        
        

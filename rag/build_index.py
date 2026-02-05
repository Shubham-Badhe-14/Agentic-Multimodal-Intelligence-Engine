
import chromadb
import json
import os
import sys

# Add parent dir to path to import config/embeddings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.embeddings import LocalEmbeddings
from config import config

def build_index():
    print("Initializing Vector DB...")
    chroma_client = chromadb.PersistentClient(path=config.VECTOR_DB_PATH)
    
    # Create or get collection
    # We will use our own embedding function logic, but Chroma needs an embedding function if we don't pass embeddings directly.
    # However, to keep it modular, let's pre-compute embeddings or just use a custom wrapper if chroma supports it easily.
    # For simplicity, we'll iterate and add.
    
    collection = chroma_client.get_or_create_collection(name="aerial_hazards")
    
    # Check if empty (simple check)
    if collection.count() > 0:
        print(f"Collection already has {collection.count()} items. Clearing logic could be added here if needed.")
        # For this demo, let's clear it to ensure fresh data
        # chromadb doesn't have a simple clear() on collection in all versions, 
        # but we can delete all ids if we knew them. Re-creating is easier.
        chroma_client.delete_collection("aerial_hazards")
        collection = chroma_client.create_collection(name="aerial_hazards")

    # Load Docs
    docs_path = os.path.join(os.path.dirname(__file__), "knowledge_docs", "hazards.json")
    if not os.path.exists(docs_path):
        print(f"Error: {docs_path} not found.")
        return

    with open(docs_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} documents.")
    
    embedder = LocalEmbeddings(config.EMBEDDING_MODEL)
    
    documents = []
    metadatas = []
    ids = []
    
    for item in data:
        # We embed the content.
        # We store metadata for retrieval context.
        documents.append(item["content"])
        metadatas.append({
            "category": item["category"],
            "risk_level": item["risk_level"],
            "full_json": json.dumps(item)
        })
        ids.append(item["id"])

    print("Generating embeddings...")
    embeddings = embedder.embed_documents(documents)
    
    print("Adding to collection...")
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"Index built successfully with {collection.count()} documents.")

if __name__ == "__main__":
    build_index()

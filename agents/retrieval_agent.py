
import chromadb
import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import config
from rag.embeddings import LocalEmbeddings

class RetrievalAgent:
    def __init__(self):
        print("Initializing Retrieval Agent...")
        try:
            self.client = chromadb.PersistentClient(path=config.VECTOR_DB_PATH)
            self.collection = self.client.get_collection("aerial_hazards")
            self.embedder = LocalEmbeddings(config.EMBEDDING_MODEL)
        except Exception as e:
             print(f"Warning: Vector DB not ready. {e}")
             self.collection = None

    def retrieve_rules(self, query_terms: list, n_results=2):
        """
        Retrieve relevant rules based on detected objects or scene context.
        """
        if not self.collection:
            return []

        # Construct a query string
        # Filter empty strings and de-duplicate
        clean_terms = list(set([t for t in query_terms if t]))
        
        # If we have too many terms, it dilutes the query. Prioritize Scene Type.
        # But for now, just joining them is the standard baseline.
        query_text = " ".join(clean_terms)
        print(f"Retrieval Agent querying: {query_text}")
        
        query_embedding = self.embedder.embed_query(query_text)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        retrieved_items = []
        if results['documents']:
             for i, doc in enumerate(results['documents'][0]):
                 meta = results['metadatas'][0][i]
                 retrieved_items.append({
                     "rule": doc,
                     "category": meta.get("category", "General"),
                     "risk_level": meta.get("risk_level", "Unknown")
                 })
                 
        return retrieved_items

if __name__ == "__main__":
    pass

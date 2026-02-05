
from sentence_transformers import SentenceTransformer
import os

class LocalEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        # Load model locally (will download first time)
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode([text])[0]
        return embedding.tolist()

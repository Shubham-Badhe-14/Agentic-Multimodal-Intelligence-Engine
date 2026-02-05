
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    VECTOR_DB_PATH = "rag/vector_store"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    VECTOR_DB_PATH = "rag/vector_store"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    YOLO_MODEL_PATH = "yolov8m.pt"  # Standard model covers Cars/Buses (Road) AND Boats (Maritime)
    
    
    # Validation
    if not GEMINI_API_KEY:
        print("WARNING: GEMINI_API_KEY not found in environment variables.")

config = Config()

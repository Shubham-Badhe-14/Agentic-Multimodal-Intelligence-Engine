# Agentic Multimodal Intelligence Engine

A local-first, zero-cost, portfolio-grade AI system for Aerial & Outdoor Scene Intelligence.

## 🎯 System Goals
- **Analyze** aerial/outdoor images.
- **Extract** objects and regions (YOLOv8).
- **Reason** about scenes using Vision-Language Models (Gemini).
- **Retrieve** domain knowledge via local Vector RAG (ChromaDB).
- **Assess** risks and anomalies.
- **Produce** structured decision reports.

**Design Philosophy**: Modular Agents, Clean Architecture, Zero-Cost (Free Tier/Local).

## 🏗 Architecture

### Agent Pipeline
The system uses a sequential agentic workflow:
1. **👁 Vision Agent**: Detects objects (Cars, People, Hazards) using `YOLOv8`.
2. **🧾 Scene Agent**: Analyzes environment context using `Gemini 1.5 Flash`.
3. **📚 Retrieval Agent**: Fetches safety rules from local `ChromaDB` vector store based on detections.
4. **⚠️ Risk Agent**: Synthesizes detections, scene context, and rules to identify hazards.
5. **🔗 Fusion Agent**: Merges all signals into a unified state.
6. **📋 Decision Agent**: Generates a final human-readable report and safety score.

### Multimodal RAG
- **Docs**: JSON-based safety rules (FAA, OSHA style guidelines).
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (Local, CPU-friendly).
- **Store**: `ChromaDB` (Local persistence).
- **Flow**: `Image -> Detections (Keywords) -> Vector Search -> Context Injection`.

## 🧰 Tech Stack
- **Orchestration**: Custom Python Classes (Crew-style).
- **Vision**: `ultralytics` (YOLOv8).
- **LLM/VLM**: `google-generativeai` (Gemini API - Free Tier).
- **Vector DB**: `chromadb`.
- **UI**: `streamlit`.

## 🚀 Setup & Run

1. **Clone & Install**
   ```bash
   git clone <repo>
   cd multimodal_intelligence
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Environment**
   Create a `.env` file:
   ```bash
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Build Knowledge Base**
   Initialize the local vector database:
   ```bash
   python rag/build_index.py
   ```

4. **Run Dashboard**
   ```bash
   streamlit run ui/streamlit_app.py
   ```

## 📊 Evaluation
- **Safety Score**: 0-100 metric based on risk severity.
- **Confidence**: Driven by YOLO confidence and Gemini reasoning.

## 💰 Cost Note
Designed to run entirely on free tiers:
- **Compute**: Local CPU (YOLO Nano, Embeddings).
- **API**: Gemini Free Tier.
- **Storage**: Local Disk.

---
**Status**: Prototype Ready.

# AI Co-Worker Engine — Prototype

A modular AI engine that powers virtual colleagues (NPCs) for Edtronaut's job simulation platform. This engine simulates a realistic workplace environment where learners interact with AI personas (CEO, CHRO, Regional Manager) to solve business problems.

## 🚀 Key Features

-   **Multi-Agent Orchestration**: Powered by **LangGraph** (StateGraph) for complex, stateful conversation flows with conditional routing.
-   **Hybrid Memory**: Combines short-term conversation buffers with **Milvus Vector DB** for long-term semantic recall of key decisions/facts.
-   **Advanced RAG Pipeline**: Two-stage retrieval using **Milvus (BGE-M3)** for high recall (top-15) and **BGE Reranker** for high precision (top-5).
-   **Supervisor Layer**: An invisible "Director" agent that monitors conversation quality, detects jailbreaks/drift, and injects hidden guidance.

## 🏗️ Project Structure

```
prototype/
├── knowledge/              # RAG Source Documents (Markdown & Text)
│   ├── gucci_group.md
│   ├── competency_framework.md
│   ├── regional_insights.md
│   └── ... (.txt files)
├── engine/                 # Core Engine Modules
│   ├── config.py           # Configuration & Envs
│   ├── personas.py         # Persona Definitions (System Prompts, Guardrails)
│   ├── memory.py           # Hybrid Memory (Short-term + Milvus Long-term)
│   ├── knowledge_base.py   # RAG Pipeline (Milvus + BGE Reranker)
│   ├── agent.py            # NPCAgent (Context Assembly + LLM Call)
│   ├── supervisor.py       # Director Agent (Evaluator, Guardrails)
│   ├── orchestrator.py     # LangGraph Orchestration Logic
│   └── tools.py            # Simulation Tools Implementation
├── static/                 # Frontend (HTML/CSS/JS)
├── server.py               # FastAPI Backend
├── eval_retrieval.py       # RAG Evaluation Script (hits@k)
└── docker-compose.yml      # Infrastructure (Milvus, Etcd, MinIO)
```

## 🛠️ Prerequisites

-   **Python 3.10+**
-   **Docker & Docker Compose** (for Milvus Vector DB)
-   **Google Gemini API Key** (for LLM)

## ⚡ Quick Start

### 1. Setup Environment

Create a `.env` file in the `prototype/` directory:
```env
# .env
GOOGLE_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=google
```

### 2. Start Infrastructure (Milvus)

```bash
docker-compose up -d
```
*Wait for containers to be healthy (~30s).*

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Server

```bash
uvicorn server:app --reload
```
Open **http://127.0.0.1:8000** in your browser to interact with the AI Co-Workers.

## 📊 Evaluation

To measure the effectiveness of the retrieval pipeline (Vector Search vs. Reranked), run the evaluation script:

```bash
python eval_retrieval.py
```
This will output `hits@k` metrics comparing Milvus-only retrieval against the full Reranker pipeline.

## 🧠 Architecture Highlights

### LangGraph Flow
```mermaid
graph TD
    Start([User Input]) --> Supervisor[Supervisor Agent]
    Supervisor -->|Directives| Agent[Persona Agent]
    Agent --> Memory[Hybrid Memory]
    Agent --> RAG[RAG Pipeline]
    RAG -->|Context| Agent
    Agent --> End([Response])
```

### Hybrid Memory
-   **Short-term**: In-memory list of recent conversation turns.
-   **Long-term**: Key facts/decisions extracted, embedded (BGE-M3), and stored in Milvus. Retrieved contextually based on semantic relevance to the current query.

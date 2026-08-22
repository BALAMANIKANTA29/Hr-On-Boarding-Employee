# HR Onboarding AI Assistant

![App Screenshot](screenshot.png)

An AI-powered HR onboarding assistant with **hybrid RAG** (BM25 + Vector Search + Cross-Encoder Reranking), **task management**, and a conversational LLM agent.

---

## Architecture

```
frontend/          React UI (chat + task sidebar)
backend/
  agent/           LLM agent with OpenAI tool calling
  rag/             Hybrid retriever: embeddings + BM25 + reranker
  database/        SQLAlchemy async ORM (SQLite)
  evaluation/      Automated RAG + task evaluation suite
documents/         HR policy markdown files (ingested at startup)
tests/             Pytest unit & integration tests
```

---

## Quick Start

### 1. Backend

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure API key
copy .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# Run the server
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The server will automatically:
- Create SQLite database at `./data/tasks.db`
- Download embedding model (`BAAI/bge-small-en-v1.5`) on first run
- Download reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on first run
- Ingest all markdown files in `./documents/` into ChromaDB

### 2. Frontend

```bash
cd frontend
npm install
npm start        # Opens http://localhost:3000
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/chat` | Send a chat message |
| `GET`  | `/api/tasks` | List tasks (filterable) |
| `POST` | `/api/tasks` | Create a task |
| `GET`  | `/api/tasks/{id}` | Get task by ID |
| `PATCH`| `/api/tasks/{id}` | Update task status |
| `DELETE`| `/api/tasks/{id}` | Delete a task |
| `POST` | `/api/admin/ingest` | Re-ingest documents |
| `GET`  | `/api/health` | Health check |

---

## Running Tests

```bash
pytest
```

---

## Running Evaluation

```bash
python -m backend.evaluation.evaluate
```

This measures:
- **RAG accuracy** — factual Q&A with keyword/source matching
- **OOS detection** — rejection of out-of-scope questions  
- **Task accuracy** — multi-turn task creation and completion flows

---

## Adding More HR Documents

Drop any `.pdf` or `.md` file into the `documents/` folder, then:

```bash
# Force re-ingest all documents
curl -X POST "http://localhost:8000/api/admin/ingest?force=true"
```

---

## Configuration

All settings are in `backend/config.py` and can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required: your OpenAI key |
| `OPENAI_MODEL` | `gpt-4` | Model name |

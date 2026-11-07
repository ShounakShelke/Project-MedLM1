# LLM-MedLM1 — Day 9 Frontend & API

This application provides a clinical AI conversational assistant interface grounded in a local Qdrant vector knowledge base and structured knowledge graph.

---

## Option 1: Instant Single-Server Web UI (Recommended)

Run the backend server, which automatically serves the interactive chat frontend directly at `http://127.0.0.1:8000`:

```bash
# From workspace root:
./MedLM-1(Beta) Release 1.0.2/run_frontend.sh

# Or directly with uvicorn:
uvicorn main:app --app-dir MedLM-1(Beta) Release 1.0.2/application --host 127.0.0.1 --port 8000 --reload
```

Open your browser to:
- **Web UI:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## Option 2: Full-Stack React + Vite Development Server

If you wish to develop and run the React/TypeScript frontend component (`App.tsx`) separately with Hot Module Reloading:

1. **Start the API backend:**
   ```bash
   ./MedLM-1(Beta) Release 1.0.2/run_frontend.sh
   ```

2. **In a second terminal, start the Vite frontend:**
   ```bash
   cd MedLM-1(Beta) Release 1.0.2/application/frontend
   npm install
   npm run dev
   ```

3. Open your browser to:
   - **Vite React UI:** [http://localhost:5173](http://localhost:5173)

---

## Features
- **Auto Router:** Selects between RAG vector search, Knowledge Graph relationship lookup, or hybrid retrieval.
- **Safety Pre-Check:** Automatically blocks personal medical diagnosis, prescribing requests, and prompt injection attempts.
- **Evidence Provenance:** Cites source chunk identifiers (`[SRC_ID]`) and provides collapsible source inspection cards.
- **Offline Capable:** Runs locally using sentence-transformers and local Qdrant storage.

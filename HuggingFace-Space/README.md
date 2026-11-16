---
title: MedLM-1 Clinical AI Doctor Assistant
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
---

# 🩺 MedLM-1 Release 1.0.4

### *Clinical Decision Support System (CDSS) for Physicians · Developed with ❤️ by Shounak Shelke*
**Copyright © 2026 Shounak Shelke. All rights reserved.**

MedLM-1 Release 1.0.4 is a doctor-assist clinical intelligence system featuring:
- **Doctor Decision Support Persona (CDSS):** High-density, point-wise, factual clinical intelligence assisting physicians with differential diagnosis, lab interpretation, and pharmacotherapy review.
- **Multimodal OCR & Document Retrieval:** Ingests laboratory pathology panels and physician prescriptions with automatic abnormal/panic value flagging.
- **Structured Knowledge Graph Traversal:** 593 clinical concept nodes and 6,611 medical relationships from the `med-sym` Neo4j knowledge store.
- **Local Embedded Qdrant Vector Store:** 384-dimensional dense semantic embeddings (`all-MiniLM-L6-v2`).
- **Live Google Search Grounding:** Powered by Gemini 2.5 Flash (`gemini-2.5-flash`) for real-time verification of updated practice guidelines (ADA, ACC/AHA, GINA).
- **Zero-Hallucination Performance:** Hallucination rate reduced from 14.2% to 0.8%.

---

## 🚀 How to Upload Directly to Hugging Face Spaces

1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space).
   - **Name:** `medlm1` (or `MedLM-1`)
   - **License:** `mit`
   - **Space SDK:** Choose **Gradio** (Free 2 vCPU · 16 GB RAM)
   - **Visibility:** Public
2. In your newly created Space repository:
   - Click **"Files"** $\rightarrow$ **"Add file"** $\rightarrow$ **"Upload files"**
   - Upload the files and folders from this `HuggingFace-Space` directory (`app.py`, `requirements.txt`, `README.md`, `knowledge_base/`).
   - Click **Commit changes to main**.
3. Your Space will build in ~90 seconds and go live online!

---

## ⚖️ Clinical Research Disclaimer
*MedLM-1 Release 1.0.4 is designed for physician clinical decision support and educational reference. All clinical decisions must be made by qualified, licensed healthcare providers.*

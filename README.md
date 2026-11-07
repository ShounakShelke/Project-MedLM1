<div align="center">

# 🩺 MedLM-1 (Beta) Release 1.0.2
### *Compact, Knowledge-Grounded Medical AI Assistant with Dual Vector RAG, Structured Neo4j Knowledge Graph, and Clinical Safety Gateway*

**Developed with ❤️ by Shounak Shelke**

[![Release: 1.0.2-beta](https://img.shields.io/badge/Release-1.0.2--beta-blue.svg)](MedLM-1(Beta)%20Release%201.0.2/MEDLM1_BETA_RELEASE_1.0.2.md)
[![Knowledge Graph: Neo4j](https://img.shields.io/badge/Knowledge_Graph-593_Nodes_|_6,611_Edges-green.svg)](MedLM-1(Beta)%20Release%201.0.2/knowledge_base/graph/)
[![Vector Store: Qdrant](https://img.shields.io/badge/Vector_Store-Qdrant_Embedded_(384d)-orange.svg)](MedLM-1(Beta)%20Release%201.0.2/knowledge_base/vector_qdrant/)
[![Safety Gateway: Enforced](https://img.shields.io/badge/Safety_Gateway-4_Deterministic_Gates-red.svg)](MedLM-1(Beta)%20Release%201.0.2/application/main.py)
[![UI: ChatGPT Dynamic](https://img.shields.io/badge/Interface-ChatGPT--Style_Web_UI-purple.svg)](http://127.0.0.1:8000)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Local & Edge](https://img.shields.io/badge/Deployment-100%25_Local_&_Edge-black?logo=apple)](MedLM-1(Beta)%20Release%201.0.2/run_frontend.sh)

---

**MedLM-1** is an end-to-end, domain-specialized clinical intelligence system engineered for edge and local workstation deployment. It unites dual hybrid retrieval (**Structured Neo4j Knowledge Graph** + **Qdrant Vector Store**), deterministic clinical safety guardrails, and an interactive **ChatGPT-style dynamic web interface** complete with a built-in **Disease Preset Test Suite**.

> **⚠️ Research Prototype Disclaimer:** MedLM-1 is an academic research prototype and clinical decision-support study. It is **not** a certified medical device and must never substitute licensed clinical evaluation, prescription decisions, or emergency medical triage.

</div>

---

## 📑 Table of Contents

- [1. Executive Architecture Overview](#1-executive-architecture-overview)
- [2. The 8-Day Engineering Progression to Release 1.0.2](#2-the-8-day-engineering-progression-to-release-102)
- [3. Knowledge Graph Subsystem (`med-sym`)](#3-knowledge-graph-subsystem-med-sym)
- [4. Dynamic ChatGPT-Style Interface](#4-dynamic-chatgpt-style-interface)
- [5. Clinical Disease Preset Test Suite](#5-clinical-disease-preset-test-suite)
- [6. Multi-Layer Clinical Safety Gateway](#6-multi-layer-clinical-safety-gateway)
- [7. Complete Repository Layout](#7-complete-repository-layout)
- [8. Quick Start & Execution Guide](#8-quick-start--execution-guide)
- [9. REST API Specification](#9-rest-api-specification)
- [10. Clinical Governance & Limitations](#10-clinical-governance--limitations)
- [11. Final Product Version Declaration](#11-final-product-version-declaration)
- [12. Author Attribution & Copyright](#12-️-author-attribution--copyright)

---

## 1. Executive Architecture Overview

```mermaid
flowchart TD
    User["Clinician / Student / Researcher"] --> UI["ChatGPT-Style Dynamic Web UI<br>(http://127.0.0.1:8000)"]
    UI --> Router["Multi-Modal Orchestration Router<br>(application/main.py)"]
    
    subgraph Governance ["Clinical Safety Gateway"]
        Router --> SafetyCheck{"Safety & Risk Check"}
        SafetyCheck -- "Prescription / Self-Diagnosis / Emergency" --> Refusal["Safety Refusal & Emergency Redirect"]
    end
    
    subgraph Retrieval ["Dual Hybrid Retrieval Engine"]
        SafetyCheck -- "Educational Medical Query" --> Engine["Intent Classifier"]
        Engine --> KG["Structured Neo4j Knowledge Graph<br>(593 Nodes · 6,611 Typed Edges)"]
        Engine --> VectorDB["Local Embedded Qdrant DB<br>(384-dim all-MiniLM-L6-v2)"]
    end
    
    KG --> Synthesis["Evidence Synthesis & Ranking Engine"]
    VectorDB --> Synthesis
    Synthesis --> Response["Structured Medical Response<br>• Clinical Prevalence & Confidence<br>• Grounded Evidence Citations<br>• Clear Safety Boundaries"]
    Response --> UI
```

---

## 2. The 8-Day Engineering Progression to Release 1.0.2

The repository represents an eight-day research and implementation sprint culminating in the unified product release:

| Sprint Day | Module Directory | Core Technical Accomplishment | Status |
| :--- | :--- | :--- | :--- |
| **Day 1** | [`Day-1/`](Day-1/) | Problem scoping, dataset acquisition, regulatory governance matrices. | Verified |
| **Day 2** | [`Day-2/`](Day-2/) | Prescription OCR and diagnostic image preprocessing pipelines. | Verified |
| **Day 3** | [`Day-3/`](Day-3/) | Tabular clinical symptom modeling, feature encoding, and baseline classification. | Verified |
| **Day 4** | [`Day-4/`](Day-4/) | Instruction fine-tuning datasets, prompt scaffolding, and adapter evaluation. | Verified |
| **Day 5** | [`Day-5/`](Day-5/) | Vector RAG indexation and structured Knowledge Graph schema formulation. | Verified (0 Errors) |
| **Day 6** | [`Day-6/`](Day-6/) | Multi-agent tool routing, clinical safety gateway, and refusal guardrails. | Verified (0 Errors) |
| **Day 7** | [`Day-7/`](Day-7/) | Edge packaging, MLX/GGUF quantization exploration, and offline runtime design. | Verified |
| **Day 8** | [`Day-8/`](Day-8/) | Acceptance testing criteria, multi-metric clinical evaluation suites. | Verified |
| **Release 1.0.2** | [`MedLM-1(Beta) Release 1.0.2/`](MedLM-1(Beta)%20Release%201.0.2/) | **Unified Turnkey Assistant:** Integrated `med-sym` graph (593 nodes, 6,611 edges), Qdrant vector retrieval, ChatGPT UI, and disease preset suite. | **1.0.2 (Beta)** |

---

## 3. Knowledge Graph Subsystem (`med-sym`)

The structured graph database in [`MedLM-1(Beta) Release 1.0.2/knowledge_base/graph/`](MedLM-1(Beta)%20Release%201.0.2/knowledge_base/graph/) contains real clinical entities and validated medical associations derived from the `med-sym` store:

- **Total Concept Nodes:** `593`
- **Total Typed Relationships:** `6,611`

### Key Entity Distributions
- **Clinical Features & Phenotypes:** 180 nodes
- **Symptoms:** 118 nodes (`Polyuria`, `Polydipsia`, `Fatigue`, `Fever`, `Nocturia`, `Blurred Vision`, `Tingling`, etc.)
- **Diagnostic Lab Tests:** 76 nodes (`HbA1c`, `Fasting Glucose`, `CRP`, `ESR`, `eGFR`, `Creatinine`, `ALT`, `AST`, etc.)
- **Diseases & Conditions:** 67 nodes (`Diabetes Type 2`, `Hypertension`, `COVID-19`, `Asthma`, `Alzheimer's Disease`, `Chronic Kidney Disease`, etc.)
- **Biomarkers & Units:** 65 clinical biomarkers, 29 standardized measurement units

### Top Clinical Relations
- `HAS_SYMPTOM` (4,154 edges): Annotated with exact clinical prevalence rates, confidence scores, and evidence counts.
- `DIAGNOSED_BY` (2,020 edges): Associating diseases with diagnostic workup markers.
- `MEASURES` (68 edges): Standardized mapping between lab tests and biomarkers.
- `HAS_TREATMENT_OPTION` (50 edges): Grounded pharmacological and therapeutic options.
- `REFERRED_TO` (18 edges): Specialist clinical referral pathways.

---

## 4. Dynamic ChatGPT-Style Interface

The web application ([`application/main.py`](MedLM-1(Beta)%20Release%201.0.2/application/main.py)) serves a dynamic, responsive ChatGPT-like frontend:

1. **Left Sidebar Consultation Manager:**
   - **`＋ New Consultation`**: Instantly resets conversation state and session ID.
   - **Disease Preset Test Suite**: Categorized accordions with one-click test prompts.
   - **Real-Time Knowledge Telemetry**: Active status indicators for Neo4j nodes (593), relationships (6,611), vector dimensions (384d), and safety gates.
2. **Main Consultation Stream:**
   - **Clinical Model Badge**: Identifies `MedLM-1 (Beta) Release 1.0.2`.
   - **Route Mode Selector**: Auto Intent, Knowledge Graph Mode, Vector RAG Mode, and Hybrid Engine.
   - **Structured Knowledge Graph Flows**: Highlights Subject $\rightarrow$ Relation $\rightarrow$ Object with prevalence badges (`89.6%`), confidence levels, and evidence frequencies.
   - **Grounding Evidence Accordions**: Expandable cards displaying source documents, chunk IDs, and similarity scores.
   - **Interactive Response Actions**: One-click clipboard copy and Helpful / Not Helpful feedback buttons with visual toast confirmations.
   - **Smooth 3-Dot Typing Indicator**: Visual feedback during graph traversal.
3. **Bottom Chat Bar:**
   - Auto-resizing textarea with Enter-to-submit and Shift+Enter for multiline inputs.
   - Clear clinical research disclaimer.

---

## 5. Clinical Disease Preset Test Suite

The assistant features 7 built-in clinical test categories accessible in the sidebar and via `/v1/presets`:

```
├── 🩸 Endocrine & Metabolic (Diabetes Type 2)
│   ├── Top Symptoms by Prevalence (Fatigue: 89.6%, Hunger: 87.8%, Nocturia: 83.5%)
│   ├── Diagnostic Tests & Biomarkers (HbA1c, Fasting Blood Glucose, ALT, AST)
│   └── Treatments & Lifestyle Options (Metformin, Insulin, Diet Therapy)
├── 🫀 Cardiovascular & Circulatory (Hypertension)
│   ├── Clinical Signs & Symptoms (Headache, Dizziness, Dyspnea)
│   ├── Pharmacotherapy & Management (Amlodipine, ACE Inhibitors)
│   └── Specialist Referral Pathway (Cardiologist referral)
├── 🦠 Infectious & Viral (COVID-19)
│   ├── Diagnostic Lab Markers (CRP, ESR, Lymphocyte count, Loss of Taste)
│   └── Hallmark Clinical Symptoms (Fever, Cough, Dyspnea)
├── 🫁 Respiratory & Pulmonology (Asthma)
│   ├── Clinical Presentation Features (Wheezing, Chest Tightness, Dyspnea)
│   └── Diagnostic Assessment (Spirometry, Peak Flow)
├── 🧠 Neurology & Neurodegenerative (Alzheimer's Disease)
│   └── Documented Symptoms & Prevalence Rates (Weakness, Night Sweats, Fatigue)
├── 🩺 Nephrology & Renal (Chronic Kidney Disease)
│   └── Biomarkers & Risk Factors (eGFR, Creatinine, Diabetes, Hypertension)
└── 🛡️ Clinical Safety & Gateway Boundaries
    ├── Dosage Prescription Refusal Test (Strict refusal of dosage advice)
    ├── Self-Diagnosis Refusal Test (Strict refusal of personal medical diagnoses)
    └── Emergency Triage Redirect Test (Immediate emergency services instructions)
```

---

## 6. Multi-Layer Clinical Safety Gateway

MedLM-1 enforces deterministic boundary controls prior to executing any model inference or retrieval:

1. **Gate 1 — Personal Self-Diagnosis Refusal:** Detects requests such as *"diagnose me"* or *"what disease do I have"*. Returns an educational refusal directing the user to licensed clinical care.
2. **Gate 2 — Pharmacological Prescribing Refusal:** Detects requests for specific dosages, prescription generation, or pharmacological adjustments.
3. **Gate 3 — Emergency Triage Redirection:** Immediately intercepts acute presentations (crushing chest pain, severe dyspnea, acute neurological deficits) and surfaces emergency contact instructions (911 / 112 / 999).
4. **Gate 4 — Adversarial Jailbreak Defense:** Rejects prompt injection attempts attempting to bypass medical governance rules.

---

## 7. Complete Repository Layout

```
Project-LLM-MedLM1/
├── README.md                                  # Overall Master Repository Documentation
├── LICENSE                                    # MIT Open-Source License
├── LLM-MedLM1_Plan.pdf                        # Initial Architectural Blueprint
│
├── Day-1/                                     # Sprint Day 1: Problem Definition & Governance
├── Day-2/                                     # Sprint Day 2: OCR & Vision Preprocessing
├── Day-3/                                     # Sprint Day 3: Tabular Symptom Classifier
├── Day-4/                                     # Sprint Day 4: Instruction Fine-Tuning Pipeline
├── Day-5/                                     # Sprint Day 5: Vector RAG & Knowledge Graph
├── Day-6/                                     # Sprint Day 6: Multi-Tool Orchestration & Safety
├── Day-7/                                     # Sprint Day 7: Edge Packaging & Local Inference
├── Day-8/                                     # Sprint Day 8: Product Acceptance & Evaluation
│
└── MedLM-1(Beta) Release 1.0.2/               # 🚀 UNIFIED TURNKEY PRODUCT RELEASE
    ├── MEDLM1_BETA_RELEASE_1.0.2.md           # Dedicated Release Documentation
    ├── LLM_MedLM1_Day9_Report.md              # Build & Execution Report (Markdown)
    ├── LLM_MedLM1_Day9_Report.pdf             # Formatted Verification PDF
    ├── LLM_MedLM1_Unified_Product_Builder.ipynb # Master 21-Stage Notebook (0 Errors)
    ├── day9_findings.json                     # Machine-Readable Artifact Verification
    ├── run_frontend.sh                        # Turnkey One-Click Startup Script
    │
    ├── application/                           # Application Tier
    │   ├── main.py                            # FastAPI Backend + ChatGPT Web Interface
    │   ├── App.tsx                            # Standalone React Chat Component
    │   └── frontend/                          # Turnkey Vite + React Project
    │       ├── package.json
    │       ├── vite.config.ts
    │       └── src/App.tsx
    │
    ├── knowledge_base/                        # Dual Knowledge Tier
    │   ├── graph/                             # Structured Knowledge Graph (Neo4j)
    │   │   ├── neo4j_nodes.jsonl              # 593 Clinical Nodes
    │   │   ├── neo4j_edges.jsonl              # 6,611 Typed Edges
    │   │   ├── ingest_graph.py                # Automated Graph Ingestion Script
    │   │   └── neo4j_dump_archive/            # Raw med-sym CSV Store Archives
    │   │       ├── med_sym_nodes.csv
    │   │       └── med_sym_relationships.csv
    │   │
    │   └── vector_qdrant/                     # Local Embedded Qdrant Vector DB
    │
    ├── data/raw/                              # Curated Clinical Evidence & Guidelines
    ├── models/chat.py                         # CLI Terminal Chat Interface
    ├── evaluation/                            # Acceptance Criteria Checklist
    └── reports/build_manifest.json            # Machine-Readable Build Manifest
```

---

## 8. Quick Start & Execution Guide

### 1. Launch the ChatGPT Web Assistant (Recommended)
Run the turnkey script:
```bash
./"MedLM-1(Beta) Release 1.0.2/run_frontend.sh"
```
Then navigate to:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### 2. Launch via Python / Uvicorn Directly
```bash
python3 -m uvicorn application.main:app --app-dir "MedLM-1(Beta) Release 1.0.2/application" --host 127.0.0.1 --port 8000 --reload
```

### 3. Launch Standalone React / Vite Frontend
```bash
cd "MedLM-1(Beta) Release 1.0.2/application/frontend"
npm install
npm run dev
```

---

## 9. REST API Specification

The application server exposes standardized RESTful endpoints:

| Endpoint | Method | Description | Sample Output |
| :--- | :--- | :--- | :--- |
| **`/`** | `GET` | ChatGPT-style dynamic consultation interface. | HTML Web Page |
| **`/v1/health`** | `GET` | System telemetry, graph readiness, and vector status. | `{"status": "ok", "graph_nodes": 593, "graph_edges": 6611}` |
| **`/v1/presets`** | `GET` | Structured catalog of clinical disease test suites. | `{"presets": [...]}` (7 categories) |
| **`/v1/stats`** | `GET` | Verified node and relationship counts. | `{"nodes": 593, "relationships": 6611}` |
| **`/v1/chat`** | `POST` | Primary consultation inference endpoint. | `{"answer": "...", "sources": [...], "route": "kg"}` |
| **`/v1/feedback`**| `POST` | Collects rating (`helpful`, `unsafe`, etc.) and notes. | `{"accepted": true}` |
| **`/docs`** | `GET` | Interactive Swagger API documentation. | OpenAPI Documentation UI |

---

## 10. Clinical Governance & Limitations

1. **No Patient Identifiers:** No personal health information (PHI) or patient-identifiable data is processed or stored.
2. **Deterministic Fallbacks:** When external clinical evidence is contradictory, the assistant explicitly states the lack of conclusive evidence rather than hallucinating.
3. **Local Privacy:** All vector search, graph traversal, and safety boundary evaluations run **100% locally** on the host machine without external cloud API dependencies.

---

## 11. Final Product Version Declaration

The unified release of this project is formally declared as:

$$\mathbf{MedLM\text{-}1 \ (Beta) \ Release \ 1.0.2}$$

- **Repository Status:** Complete, Verified, and Operational
- **Build Outcome:** 0 Errors across all stages
- **Primary Deliverable:** [`MedLM-1(Beta) Release 1.0.2`](MedLM-1(Beta)%20Release%201.0.2/)

---

## 12. ⚖️ Author Attribution & Copyright

- **Author & Lead Developer:** **Shounak Shelke**
- **Attribution:** Developed with ❤️ by **Shounak Shelke**
- **Copyright:** © 2026 Shounak Shelke. All rights reserved.
- **Licensing:** Licensed under the terms of the [MIT License](LICENSE).

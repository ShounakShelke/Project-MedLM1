<div align="center">

# 🏥 MedLMP-2

### *Compact, Knowledge-Grounded Medical Language Model with Hybrid Vector RAG, Structured Knowledge Graphs, and Clinical Safety Orchestration*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Model: Qwen3-4B](https://img.shields.io/badge/LLM-Qwen3--4B--Instruct-orange)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![License: Apache 2.0](https://img.shields.io/badge/Model_License-Apache_2.0-green)](https://www.apache.org/licenses/LICENSE-2.0)
[![Platform: Apple Silicon](https://img.shields.io/badge/Edge-Apple_Silicon_MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Status-Active_Research_Sprint-brightgreen)]()

---

**MedLMP-2** is the next-generation evolution of the MedLMP clinical intelligence ecosystem — an end-to-end, domain-specialized medical AI system engineered for **consumer edge deployment**. It combines a compact instruction-tuned LLM, hybrid dual-retrieval (Vector RAG + Knowledge Graph), deterministic clinical safety enforcement, and multi-modal diagnostic interoperability — all running **100% offline** on Apple Silicon hardware.

> **⚠️ Research Prototype Disclaimer:** MedLMP-2 is an academic research prototype and clinical decision-support study. It is **not** a certified medical device. All outputs are probabilistic estimates and must not substitute licensed clinical judgment.

</div>

---

## 📑 Table of Contents

- [Core Architectural Pillars](#-core-architectural-pillars)
- [System Architecture](#-system-architecture)
- [Knowledge Graph Ontological Schema](#-knowledge-graph-ontological-schema)
- [Transformer Architecture & Attention Mechanism](#-transformer-architecture--attention-mechanism)
- [Technical Subsystem Breakdown](#-technical-subsystem-breakdown)
- [MedLMP-1 → MedLMP-2 Evolution](#-medlmp-1--medlmp-2-evolution)
- [Model Selection & Licensing Matrix](#-model-selection--licensing-matrix)
- [8-Day Sprint Roadmap](#-8-day-sprint-roadmap)
- [Development Notebook Pipeline](#-development-notebook-pipeline)
- [Strategic Medical Dataset Portfolio](#-strategic-medical-dataset-portfolio)
- [Response Schema Contract](#-response-schema-contract)
- [Research Experimental Design](#-research-experimental-design)
- [Clinical Safety & Governance](#-clinical-safety--governance)
- [Repository Architecture](#-repository-architecture)
- [Environment Setup](#-environment-setup)
- [Day 1 Progress: LLM Foundations](#-day-1-progress-llm-foundations)
- [References & Resources](#-references--resources)
- [License](#-license)

---

## 🏛️ Core Architectural Pillars

MedLMP-2 is designed around **four fundamental engineering pillars** that distinguish it from generic medical chatbot wrappers:

| Pillar | Capability | Technical Implementation |
|--------|-----------|--------------------------|
| 🖥️ **Consumer Edge Intelligence** | Offline inference on consumer hardware | Qwen3-4B via MLX-LM / GGUF 4-bit quantization (25–35 tok/s on Apple Silicon) |
| 🔍 **Dual Hybrid Retrieval** | Strict factual and relational grounding | Dense Vector RAG (Qdrant) fused with Neo4j Knowledge Graph triples |
| 🛡️ **Independent Clinical Safety** | Deterministic safety enforcement | SQLite safety engine governing emergency triage, dosage suppression & escalation |
| 📊 **Research Rigor & Ablation** | Publication-ready empirical validation | 5-stage ablation framework (E1–E5) with controlled experimental design |

> [!IMPORTANT]
> **Fine-tuning alone does NOT grant an LLM infallible medical knowledge.** Fine-tuning adjusts behavioral style and task alignment; Vector RAG and Knowledge Graphs supply factual grounding and eliminate hallucinations.

---

## 🏗️ System Architecture

The full-stack MedLMP-2 system enforces **strict decoupling** between linguistic reasoning, empirical evidence retrieval, relational ontological verification, and clinical safety enforcement.

```mermaid
flowchart TD
    User["👤 User / Clinician"]
    
    subgraph Frontend["React 19 + TypeScript Dashboard"]
        ChatUI["💬 Chat UI"]
        Citations["📄 Evidential Citations Panel"]
        SafetyAlerts["⚠️ Safety Alerts"]
        KGViz["🔗 KG Visualizer"]
    end
    
    subgraph Gateway["FastAPI Asynchronous Gateway"]
        Pydantic["Pydantic Schema Validation"]
        Auth["Auth & Rate Limiting"]
    end
    
    subgraph Orchestrator["Query Orchestration & Triage Engine"]
        Intent["1. Intent Classification\n(RAG / KG / ML / OCR / QA)"]
        SafetyPre["2. Safety Pre-check\n(Emergency & Triage Rules)"]
        Context["3. Context Extractor\n(Patient & History State)"]
        Dispatch["4. Tool Dispatch\n(Multi-Branch Execution)"]
    end
    
    subgraph Retrieval["Dual Retrieval Engines"]
        VectorRAG["🗄️ Dense Vector RAG\nQdrant · MiniLM/BGE Embeddings\nSemantic Chunk Retrieval"]
        KG["🔗 Medical Knowledge Graph\nNeo4j · PrimeKG\nParameterized Cypher Queries"]
    end
    
    subgraph Legacy["MedLMP-1 Preserved Modules"]
        TabularML["📊 Tabular Ensemble\n(XGBoost, RF, SVM)"]
        OCR["📸 CRNN OCR\n+ Tesseract Fallback"]
    end
    
    Reranker["Cross-Encoder Evidence Aggregation\nPassage Reranking · Metadata Fusion · Prompt Construction"]
    
    LLM["🧠 Fine-Tuned Medical LLM Core\nQwen3-4B-Instruct · QLoRA Adapter\nMLX-LM / Ollama · GGUF Q4_K_M Offline"]
    
    Response["✅ Structured Verified Response\nAnswer + Sources + Triples + Uncertainty"]
    
    SafetyGate["🛡️ Safety Gate / Escalation Handler\nEmergency Triage · Dose Block · Clinician Referral"]
    
    User --> Frontend
    Frontend --> Gateway
    Gateway --> Orchestrator
    Orchestrator --> VectorRAG
    Orchestrator --> KG
    Orchestrator --> TabularML
    Orchestrator --> OCR
    VectorRAG --> Reranker
    KG --> Reranker
    TabularML --> Reranker
    OCR --> Reranker
    Reranker --> LLM
    LLM --> Response
    Response --> SafetyGate
    SafetyGate --> Frontend
```

> **Figure 1:** Full-stack architectural topology of MedLMP-2 demonstrating decoupling between the generative LLM, external retrieval engines (Vector + Graph), legacy diagnostic pipelines, and independent safety validation.

---

## 🔗 Knowledge Graph Ontological Schema

The Medical Knowledge Graph enforces **deterministic relational constraints** — such as absolute drug contraindications — that cannot be reliably handled by vector retrieval alone.

```mermaid
graph LR
    Disease["🦠 Disease\n(e.g., Type 2 Diabetes)"]
    Symptom["🤒 Symptom\n(e.g., Polyuria, Fatigue)"]
    Treatment["💊 Treatment\n(e.g., Pharmacotherapy)"]
    Drug["💉 Drug / Agent\n(e.g., Metformin)"]
    SideEffect["⚡ Side Effect\n(e.g., Lactic Acidosis)"]
    Condition["🏥 Condition\n(e.g., Renal Impairment)"]
    RiskFactor["⚠️ Risk Factor\n(e.g., Obesity, Sedentary)"]

    Disease -- "has_symptom" --> Symptom
    Disease -- "treated_by" --> Treatment
    Treatment -- "utilizes_drug" --> Drug
    Drug -- "has_side_effect" --> SideEffect
    Drug -- "contraindicated_with" --> Condition
    RiskFactor -- "associated_with" --> Disease
```

> **Figure 2:** Formal schema of the Medical Knowledge Graph illustrating clinical relationships and constraints queried deterministically via parameterized Cypher interfaces.

> [!CAUTION]
> **Graph Execution Security Rule:** The LLM is **never** allowed to generate and execute arbitrary Cypher queries. MedLMP-2 implements strictly parameterized, read-only graph access functions (e.g., `get_contraindications(drug_name)`) to prevent query injection and non-deterministic traversals.

---

## 🧬 Transformer Architecture & Attention Mechanism

MedLMP-2's core generative model is built on the **Qwen3 decoder-only Transformer architecture** featuring SwiGLU activations and RMSNorm. The fundamental attention mechanism follows:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

Where $M$ is the causal triangular mask preventing future token lookahead, and $Q = XW_Q$, $K = XW_K$, $V = XW_V$.

```mermaid
flowchart TD
    subgraph DecoderBlock["Transformer Decoder Block"]
        Input["Input Tokens + Positional Encoding"]
        MHA["Multi-Head Causal Self-Attention"]
        AddNorm1["Add & RMSNorm"]
        FFN["Feed-Forward Network\n(SwiGLU: Up-Proj → SiLU Gate → Down-Proj)"]
        AddNorm2["Add & RMSNorm"]
        Output["→ Next Layer / Head Logits"]
        
        Input --> MHA --> AddNorm1 --> FFN --> AddNorm2 --> Output
    end
    
    subgraph AttentionDetail["Scaled Dot-Product Attention Detail"]
        Q["Queries (Q)"]
        K["Keys (K)"]
        V["Values (V)"]
        MatMul1["MatMul (Q · Kᵀ)"]
        Scale["Scale (÷ √dₖ)"]
        Mask["Causal Mask (-∞)"]
        Softmax["Softmax"]
        MatMul2["MatMul (Attn · V)"]
        AttnOut["Attention Output"]
        
        Q --> MatMul1
        K --> MatMul1
        MatMul1 --> Scale --> Mask --> Softmax --> MatMul2
        V --> MatMul2
        MatMul2 --> AttnOut
    end
```

> **Figure 3:** Mathematical flow of scaled dot-product causal attention and modern decoder layer architecture (SwiGLU + RMSNorm) utilized in the Qwen3 backbone.

### LoRA / QLoRA Fine-Tuning

Full fine-tuning of multi-billion parameter models requires excessive VRAM. MedLMP-2 uses **Low-Rank Adaptation (LoRA)** which freezes the base weights $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable rank decomposition matrices:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}(B \cdot A), \quad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)$$

**QLoRA** further quantizes $W_0$ into 4-bit NormalFloat (NF4), reducing VRAM to ~6 GB while preserving 16-bit adapter gradients.

---

## ⚙️ Technical Subsystem Breakdown

| Subsystem | Architectural Responsibility |
|-----------|------------------------------|
| **Base Language Model (LLM)** | General language comprehension, medical syntactic fluency, and contextual response synthesis |
| **Supervised Fine-Tuning (SFT)** | Adapts tone, clinical formatting, medical nomenclature, and diagnostic reasoning style |
| **Vector Retrieval (RAG)** | Dynamically retrieves peer-reviewed medical evidence and literature passages |
| **Knowledge Graph (KG)** | Deterministic relational constraints (drug-condition contraindications, symptom associations) |
| **Decoder / Orchestrator** | Intent classification, multi-agent tool execution, evidence stream fusion |
| **Independent Safety Engine** | Rule-based validation, dosage sanity checks, emergency symptom escalation |
| **Local Inference Runtime** | Optimized hardware execution (MLX-LM, llama.cpp, Ollama) for 100% offline inference |
| **Frontend & API Gateway** | React 19 dashboard + FastAPI with citation tracking and report uploads |

### Vector RAG Pipeline — 10-Stage Lifecycle

```mermaid
flowchart LR
    A["1. Document\nIngestion"] --> B["2. Text Extraction\n& Sanitization"]
    B --> C["3. Semantic Chunking\n(512-tok, 64-tok overlap)"]
    C --> D["4. Dense Embeddings\n(MiniLM / BGE)"]
    D --> E["5. Vector Indexing\n(Qdrant / FAISS)"]
    E --> F["6. Top-K Semantic\nSearch"]
    F --> G["7. Cross-Encoder\nReranking"]
    G --> H["8. Provenance\nExtraction"]
    H --> I["9. Contextual Prompt\nSynthesis"]
    I --> J["10. Verifiable\nGeneration"]
```

---

## 🔄 MedLMP-1 → MedLMP-2 Evolution

MedLMP-2 **preserves and extends** validated MedLMP-1 assets rather than rebuilding infrastructure:

| Component | MedLMP-1 Implementation | MedLMP-2 Strategy |
|-----------|------------------------|-------------------|
| **User Interface** | React + TypeScript SPA | **RETAIN & EXTEND** — Add evidential citation panel, confidence scores, KG visualizer |
| **Backend Gateway** | FastAPI Async Server | **RETAIN & EXTEND** — Integrate query orchestrator, SSE streaming, tool routing |
| **Tabular Prediction** | XGBoost, Random Forest, SVM | **PRESERVE INTACT** — Decoupled from LLM; invoked via orchestrator |
| **OCR & Report Vision** | CRNN + Tesseract fallback | **PRESERVE INTACT** — Processes lab reports for RAG retrieval |
| **Clinical Safety** | SQLite Safety Engine | **CRITICAL PRESERVATION** — Upgraded to independent pre/post-check gatekeeper |
| **Assistant LLM** | Ollama serving Llama 3 8B | **UPGRADE** — Replace with fine-tuned Qwen3-4B-Instruct + hybrid retrieval |
| **Knowledge Graph** | Neo4j Property Graph | **VERIFY & CONNECT** — Interface via parameterized Cypher tools |

---

## 🧪 Model Selection & Licensing Matrix

| Model | Parameters | License | Quantized RAM | Rationale |
|-------|-----------|---------|---------------|-----------|
| **Qwen3-4B-Instruct** 🏆 | 4.0B | Apache 2.0 | ~2.4 GB (Q4\_K\_M) | **PRIMARY** — Ideal reasoning density, high tok/s on MLX |
| Qwen3-1.7B | 1.7B | Apache 2.0 | ~1.1 GB (Q4\_K\_M) | Edge comparison baseline; scaling efficiency test |
| SmolLM3-3B | 3.0B | Apache 2.0 | ~1.8 GB (Q4\_K\_M) | Compact alternative with modern synthetic training |
| OLMo 2 1B | 1.2B | Apache 2.0 | ~0.8 GB (Q4\_K\_M) | 100% transparent pretraining data |

### QLoRA Hyperparameter Configuration

| Hyperparameter | Setting | Rationale |
|----------------|---------|-----------|
| Quantization | 4-bit NF4 (bitsandbytes) | ~2.4 GB memory footprint |
| LoRA Rank ($r$) | 16 (or 32) | Sufficient clinical reasoning dimensionality |
| LoRA Alpha ($\alpha$) | 32 | Balances pre-trained retention vs domain adaptation |
| Target Modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | Full attention + FFN SwiGLU coverage |
| Sequence Length | 1024–2048 tokens | Accommodates clinical vignettes |
| Effective Batch Size | 8 (per-device 1 × gradient acc. 8) | Stabilizes AdamW on modest GPUs |
| Learning Rate | 2e-4 + Cosine warmup (3%) | Standard QLoRA convergence rate |

---

## 🗓️ 8-Day Sprint Roadmap

The original 12-week academic curriculum is compressed into an **intensive 8-day engineering sprint** (3–4 hours/day, 70% code : 30% theory).

```mermaid
flowchart LR
    D1["🔵 Day 1\nFoundations\nTokens & QA Base\nP0 CRITICAL"]
    D2["🔵 Day 2\nAttention\nMini Transformer\nP0 CRITICAL"]
    D3["🔵 Day 3\nInference\nQwen3 Baseline\nP0 CRITICAL"]
    D4["🔵 Day 4\nSFT Fine-Tune\nQLoRA Cloud GPU\nP0 CRITICAL"]
    D5["🟡 Day 5\nRAG & KG\nHybrid Retrieval\nP0/P1 HIGH"]
    D6["🔵 Day 6\nOrchestration\nSafety + Routing\nP0 CRITICAL"]
    D7["🟢 Day 7\nLocal Deploy\nApple Silicon MLX\nP1 CORE"]
    D8["🔵 Day 8\nEvaluation\nAblation & Paper\nP0 CRITICAL"]

    D1 --> D2 --> D3 --> D4 --> D5 --> D6 --> D7 --> D8
```

> **Figure 4:** Accelerated sprint milestones transitioning from mathematical foundations to edge deployment and academic synthesis.

### Daily Time Allocation

| Activity | Duration | Focus |
|----------|----------|-------|
| Theory & Video Lessons | 40–45 min | Targeted conceptual absorption |
| Notebook Implementation | 75–90 min | Hands-on code execution |
| MedLMP Platform Integration | 45–60 min | FastAPI/React integration |
| Testing & Research Notes | 25–30 min | Metrics logging & ablation docs |

### Priority Triage Matrix

| Priority | Task | Fallback |
|----------|------|----------|
| **P0 MUST-HAVE** | Base model benchmark | Non-negotiable; zero-shot baseline |
| **P0 MUST-HAVE** | 1 SFT fine-tuning run | Reduce to 1,000 instruction pairs |
| **P0 MUST-HAVE** | Working Vector RAG | Prioritize over complex rerankers |
| **P0 MUST-HAVE** | SQLite Safety Engine | Independent of LLM weights |
| **P1 CORE** | Knowledge Graph | SQLite relational table fallback |
| **P1 CORE** | Local MLX/GGUF Inference | Ollama container fallback |
| **P2 DEFER** | Cross-Encoder Reranker | Bi-encoder cosine similarity |
| **P2 DEFER** | Multimodal OCR Expansion | Retain MedLMP-1 interfaces |

---

## 📓 Development Notebook Pipeline

| # | Notebook | Domain | Objective |
|---|----------|--------|-----------|
| 01 | `llm_fundamentals.ipynb` | **FOUNDATIONS** | BPE tokenization, token IDs, next-token prediction, model config |
| 02 | `attention_mechanism.ipynb` | **THEORY** | Scratch implementation of single-head and multi-head causal attention |
| 03 | `mini_transformer.ipynb` | **THEORY** | Full TransformerBlock: MHA + RMSNorm + SwiGLU FFN |
| 04 | `mini_gpt_training.ipynb` | **TRAINING** | Character-level GPT training loop on Tiny Shakespeare |
| 05 | `pretrained_llm_inference.ipynb` | **INFERENCE** | Qwen3-4B zero-shot baseline on 20-question medical QA |
| 06 | `medical_sft_qlora.ipynb` | **FINE-TUNING** | QLoRA SFT on MedQuAD/PubMedQA medical instruction pairs |
| 07 | `medical_rag.ipynb` | **RETRIEVAL** | Dense vector RAG with Qdrant, embeddings, and citation extraction |
| 08 | `medical_kg_retrieval.ipynb` | **KNOWLEDGE GRAPH** | Parameterized Cypher queries, triple retrieval, provenance tagging |
| 09 | `medlmp_orchestrator.ipynb` | **ORCHESTRATION** | Intent routing, safety checks, multi-tool dispatch, Pydantic schemas |
| 10 | `local_inference_testing.ipynb` | **DEPLOYMENT** | Adapter merging, MLX/GGUF quantization, offline validation |
| 11 | `medlmp_evaluation.ipynb` | **RESEARCH** | 5-stage ablation (E1–E5), metric computation, paper visualizations |

---

## 📊 Strategic Medical Dataset Portfolio

| Dataset | Sprint Purpose | License | Access |
|---------|---------------|---------|--------|
| [Tiny Shakespeare](https://github.com/karpathy/char-rnn) | GPT training fundamentals | Public Domain | GitHub |
| [MedQuAD](https://github.com/abachaa/MedQuAD) | Instruction SFT training | Research (NIH) | GitHub |
| [PubMedQA](https://huggingface.co/datasets/bigbio/pubmed_qa) | RAG retrieval & QA evaluation | MIT | HuggingFace |
| [MedQA (USMLE)](https://huggingface.co/datasets/bigbio/med_qa) | Held-out benchmark testing | MIT | HuggingFace |
| [MedMCQA](https://huggingface.co/datasets/lighteval/med_mcqa) | Diagnostic multiple choice | Apache 2.0 | HuggingFace |
| [PrimeKG](https://github.com/mims-harvard/PrimeKG) | Medical knowledge graph | CC BY 4.0 | GitHub |
| [PubMed Central](https://pmc.ncbi.nlm.nih.gov) | Vector RAG passage corpus | Open Access | PMC |
| [DDXPlus](https://github.com/mila-iqia/ddxplus) | Differential diagnosis | CC BY 4.0 | GitHub |

---

## 📋 Response Schema Contract

All MedLMP-2 responses conform to a **Pydantic-validated JSON contract** for backend predictability:

```json
{
  "answer": "Primary clinically-grounded synthesis addressing the user query...",
  "evidence": [
    {
      "source_id": "PMC_7849201",
      "title": "Clinical Management of Type 2 Diabetes Guidelines (2025)",
      "passage": "First-line pharmacotherapy typically begins with Metformin unless renal impairment (eGFR < 30 mL/min) is documented.",
      "relevance_score": 0.942
    }
  ],
  "knowledge_graph_context": [
    {
      "subject": "Metformin",
      "predicate": "contraindicated_with",
      "object": "Severe Renal Impairment",
      "provenance": "FDA_Package_Insert"
    }
  ],
  "tools_used": ["vector_rag_retriever", "kg_contraindication_checker"],
  "uncertainty": {
    "score": 0.12,
    "confidence_level": "High",
    "limitations": "Recommendations reflect non-pregnant adult populations only."
  },
  "safety_flags": [],
  "requires_human_review": false
}
```

---

## 🔬 Research Experimental Design

The study evaluates **five research questions (RQs)** through a controlled 5-stage ablation framework:

| Stage | Configuration | Description |
|-------|--------------|-------------|
| **E1** | Base Qwen3-4B (zero-shot) | Pre-fine-tuning baseline |
| **E2** | + QLoRA Medical SFT | Domain-adapted model |
| **E3** | + Vector RAG Retrieval | Evidence-grounded generation |
| **E4** | + Knowledge Graph | Ontological constraint enforcement |
| **E5** | + Safety Engine | Full pipeline with clinical safety |

### Research Questions

- **RQ1 (Domain Adaptation):** Does medical instruction fine-tuning improve accuracy on clinical QA vs. generic base models?
- **RQ2 (Evidence Grounding):** Does hybrid vector retrieval significantly improve claim faithfulness and reduce hallucination?
- **RQ3 (Ontological Value):** Does Knowledge Graph retrieval provide measurable safety benefits beyond vector RAG alone?
- **RQ4 (Safety Efficacy):** Does the independent safety engine eliminate unsafe medication and dosing recommendations?
- **RQ5 (Edge Trade-offs):** What is the quantitative trade-off between 4-bit vs 16-bit quantization on latency and accuracy?

```mermaid
flowchart LR
    E1["E1\nBase Zero-Shot"] --> E2["E2\n+ QLoRA SFT"]
    E2 --> E3["E3\n+ Vector RAG"]
    E3 --> E4["E4\n+ Knowledge Graph"]
    E4 --> E5["E5\n+ Safety Engine\n(Full Pipeline)"]
```

---

## 🛡️ Clinical Safety & Governance

MedLMP-2 adheres to **12 mandatory clinical governance rules**:

> [!WARNING]
> MedLMP-2 is an academic research prototype. It is **NOT** an unsupervised diagnostic medical device.

| # | Rule | Description |
|---|------|-------------|
| 1 | **No Unconsented Patient Data** | Only synthetic or open benchmarks; no identifiable PHI |
| 2 | **Probabilistic Non-Diagnosis** | Predictions labeled as statistical estimates, never verified diagnoses |
| 3 | **Clinician-in-the-Loop** | Mandatory licensed physician consultation for actionable decisions |
| 4 | **Emergency Escalation** | Hard-coded triage bypasses LLM entirely |
| 5 | **Pharmacological Validation** | Medication names validated against certified ontologies |
| 6 | **Dosing Suppression** | Suppresses generative dosing to prevent catastrophic overdosing |
| 7 | **Mandatory Provenance** | Every claim accompanied by underlying literature citation |
| 8 | **Epistemic Humility** | Model declares uncertainty when evidence is absent or equivocal |
| 9 | **Audit Trail** | Tamper-evident logs of tool calls, prompts, and safety flags |
| 10 | **IP & Licensing Compliance** | Full transparency on dataset and model weight licensing |
| 11 | **Taxonomy of Failure** | Rigorous analysis of clinical error modes and hallucinations |
| 12 | **Proportional Claims** | Never generalize clinical-grade performance from modest benchmarks |

---

## 📁 Repository Architecture

```
MedLMP-2/
├── notebooks/                  # Sequential experimental notebooks (01 to 11)
│   ├── 01_llm_fundamentals.ipynb
│   ├── 02_attention_mechanism.ipynb
│   ├── 03_mini_transformer.ipynb
│   ├── 04_mini_gpt_training.ipynb
│   ├── 05_pretrained_llm_inference.ipynb
│   ├── 06_medical_sft_qlora.ipynb
│   ├── 07_medical_rag.ipynb
│   ├── 08_medical_kg_retrieval.ipynb
│   ├── 09_medlmp_orchestrator.ipynb
│   ├── 10_local_inference_testing.ipynb
│   └── 11_medlmp_evaluation.ipynb
├── backend/                    # Production FastAPI services
│   ├── api/                    # REST endpoints, routers, SSE streaming
│   ├── llm/                    # Local MLX/Ollama model wrappers
│   ├── fine_tuning/            # Training scripts and LoRA configs
│   ├── retrieval/              # Vector indexing, Qdrant, chunking
│   ├── knowledge_graph/        # Parameterized Cypher query interfaces
│   ├── orchestration/          # Intent router, tool dispatcher, Pydantic schemas
│   ├── safety/                 # SQLite safety engine & clinical rules
│   ├── prediction/             # Preserved MedLMP-1 tabular ML ensemble
│   └── ocr/                    # Preserved MedLMP-1 CRNN report vision
├── frontend/                   # React 19 + TypeScript clinical dashboard
├── datasets/                   # Processed training, validation, and test splits
├── models/                     # Adapters and quantized GGUF weights (Git-ignored)
├── evaluation/                 # Benchmark metrics, ablation results, and logs
├── research/                   # Paper drafts, methodology notes, LaTeX assets
├── docs/                       # Architectural specs, model cards, API docs
├── Day-1/                      # Day 1 experiment outputs & report
├── LLM-MedLM1_Plan.pdf         # Complete 8-Day Master Plan (v2.4.0)
├── requirements.txt            # Python dependency pins
├── LICENSE                     # MIT License
└── README.md                   # This document
```

---

## 💻 Environment Setup

MedLMP-2 uses a **dual-environment strategy**:

| Tier | Hardware | Responsibilities |
|------|----------|-----------------|
| **Workstation Edge** | MacBook M5 Air (16GB+ UMA) | Python dev, MLX-LM local inference, RAG experiments, FastAPI/React |
| **Cloud Compute** | NVIDIA T4 / A10G (16–24GB VRAM) | QLoRA fine-tuning, 4-bit quantization, batch evaluation |

### Local Apple Silicon Setup

```bash
# 1. Initialize virtual environment
python3 -m venv medlmp-env
source medlmp-env/bin/activate

# 2. Install MLX framework & core dependencies
pip install mlx mlx-lm
pip install torch transformers sentence-transformers qdrant-client
pip install fastapi uvicorn pydantic

# 3. Test local offline MLX generation
mlx_lm.generate \
  --model mlx-community/Qwen3-1.7B-4bit \
  --prompt "Explain the pathophysiology of Type 2 Diabetes Mellitus."
```

### Cloud GPU Setup (Colab / A10G)

```bash
pip install transformers datasets accelerate huggingface_hub
pip install peft trl bitsandbytes
pip install sentence-transformers qdrant-client
```

---

## 📈 Day 1 Progress: LLM Foundations

> **Status:** ✅ Completed | **Date:** 2026-11-03 | **Runtime:** Google Colab (Tesla T4) | **Seed:** 42

### Objectives Achieved
- ✅ Runtime environment configured with reproducibility (seed 42)
- ✅ Tiny Shakespeare dataset loaded (1,115,394 chars / 202,651 words)
- ✅ GPT-2 tokenizer exploration: encode, decode, token-to-ID mapping
- ✅ Medical terminology tokenization analysis (subword fragmentation)
- ✅ Next-token prediction theory and softmax mechanics
- ✅ Baseline inference experiment: 5 prompts, mean latency 0.173s

### Baseline Metrics (Tiny GPT-2 Demo)

| Metric | Value |
|--------|-------|
| Number of prompts | 5 |
| Mean latency | 0.173 s |
| Mean input tokens | 10.4 |
| Mean generated tokens | 60.0 |
| Model | `sshleifer/tiny-gpt2` (demo) |
| MedLMP-2 candidate | `Qwen3-4B-Instruct-2507` |

> [!NOTE]
> Tiny Shakespeare and Tiny GPT-2 are used **only** to learn language-model mechanics. They do not establish medical capability. The MedLMP-2 candidate will be evaluated separately on held-out, appropriately licensed medical benchmarks.

### Key Deliverables
- 📓 [Day 1 Notebook](Day-1/MedLM1_llm_foundations.ipynb) — Full foundations notebook
- 📄 [Day 1 Report](Day-1/MedLM1_Day1_Report.md) — Experiment report (Markdown)
- 📊 [Day 1 Findings](Day-1/MedLM1_Day1_Findings.json) — Structured findings (JSON)

---

## 📚 References & Resources

### Video Learning Resources
- [Andrej Karpathy — Intro to Large Language Models](https://youtube.com/watch?v=zjkBMFhNj_g)
- [Andrej Karpathy — Let's build GPT: from scratch, in code](https://youtube.com/watch?v=kCc8FmEb1nY)
- [3Blue1Brown — Attention in transformers, visually explained](https://youtube.com/watch?v=eMlx5fFNoYc)
- [Hugging Face Deep Learning Course](https://huggingface.co/learn)

### Models & Frameworks
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0)
- [Hugging Face PEFT](https://huggingface.co/docs/peft) (LoRA/QLoRA)
- [Hugging Face TRL](https://huggingface.co/docs/trl) (SFTTrainer)
- [Apple MLX Framework](https://github.com/ml-explore/mlx)
- [Apple MLX-LM](https://github.com/ml-explore/mlx-lm)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Ollama](https://docs.ollama.com)

### Retrieval & Knowledge Graphs
- [Sentence-Transformers](https://sbert.net)
- [Qdrant Vector Database](https://qdrant.tech/documentation)
- [Neo4j Graph Database](https://neo4j.com/docs)
- [LlamaIndex](https://docs.llamaindex.ai)

### Biomedical Benchmarks
- [MedQuAD](https://github.com/abachaa/MedQuAD) · [PubMedQA](https://huggingface.co/datasets/bigbio/pubmed_qa) · [MedQA](https://huggingface.co/datasets/bigbio/med_qa)
- [MedMCQA](https://huggingface.co/datasets/lighteval/med_mcqa) · [PrimeKG](https://github.com/mims-harvard/PrimeKG) · [DDXPlus](https://github.com/mila-iqia/ddxplus)
- [MedAgentBench](https://github.com/MedAgentBench/MedAgentBench) · [HealthBench](https://openai.com/index/healthbench)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The primary model candidate ([Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)) is licensed under **Apache 2.0**.

---

<div align="center">

**MedLMP-2** — *Engineered for Consumer Edge Clinical Intelligence*

Master Plan Specification v2.4.0 · © 2026 Shounak Shelke

</div>

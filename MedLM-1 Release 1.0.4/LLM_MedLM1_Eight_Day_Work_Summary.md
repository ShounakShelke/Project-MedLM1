# LLM-MedLM1 — Eight-Day Development & Research Log

**Purpose:** Consolidated record of the eight notebook-based learning and prototype days.  
**Status:** Notebooks generated and statically syntax-checked; runtime results must be populated from actual execution.

## Executive summary

The eight-day sprint builds the technical foundation for LLM-MedLM1, progressing from language-model fundamentals to a miniature Transformer, training/evaluation, retrieval-augmented generation, graph retrieval, orchestration, local inference/API integration, and end-to-end evaluation.

The sprint is an educational prototype programme. It does not establish clinical accuracy, medical safety, or readiness for patient-facing use. Most experiments use small general-domain or synthetic educational data. Any model or retrieval metrics must be taken from the user's own notebook execution, not inferred from the notebook's existence.

## Notebook inventory

| Day | Notebook | Primary objective |
|---|---|---|
| 1 | `MedLMP2_Day1_Foundations.ipynb` | LLM fundamentals, tokenisation, next-token prediction, logits, generation |
| 2 | `LLM_MedLM1_Day2_Transformer_Research.ipynb` | Attention, Q/K/V, causal masking, model inspection, prompt and latency experiments |
| 3 | `LLM_MedLM1_Day3_Mini_Transformer.ipynb` | Implement a small decoder-only Transformer |
| 4 | `LLM_MedLM1_Day4_Training_Evaluation.ipynb` | Train the mini Transformer and evaluate loss, perplexity, generation |
| 5 | `LLM_MedLM1_Day5_RAG_Knowledge_Graph.ipynb` | TF-IDF/dense/hybrid retrieval, RRF, NetworkX KG, evidence bundles |
| 6 | `LLM_MedLM1_Day6_Orchestration_Safety.ipynb` | Tool registry, routing, safety pre/post checks, audit trace |
| 7 | `LLM_MedLM1_Day7_Local_LLM_FastAPI.ipynb` | Open-weight inference, FastAPI scaffold, API tests, React contract |
| 8 | `LLM_MedLM1_Day8_End_to_End_Evaluation.ipynb` | Compare RAG/KG/hybrid, grounding, safety, routing, latency, ablation |

The Day 1 files were originally named with `MedLMP2`; the project was subsequently renamed to **LLM-MedLM1**. Preserve old filenames where already generated, but use LLM-MedLM1 for all new work.

---

## Day 1 — LLM foundations

### Goal
Understand the core mechanics behind autoregressive language models before implementing Transformer components.

### Topics and experiments
- Tokenisation and vocabulary.
- Token IDs and decoding.
- Next-token prediction.
- Logits, softmax, temperature, and sampling.
- Model configuration inspection.
- Tiny GPT-2 inference demonstration.
- Prompt variations and basic baseline observations.

### Dataset/model used
- Tiny Shakespeare character corpus.
- `sshleifer/tiny-gpt2` as a lightweight educational inference example.

### Expected artifacts
- Notebook outputs and prompt examples.
- Editable findings starter Markdown/PDF.
- Baseline observations recorded from actual execution.

### Limitations
Tiny Shakespeare and tiny GPT-2 are general educational resources. They are not medical training or evaluation data.

---

## Day 2 — Transformer attention and research experiments

### Goal
Understand how Transformer attention uses queries, keys, values, causal masking, and multiple heads.

### Topics and experiments
- Q/K/V projections.
- Scaled dot-product attention.
- Causal mask and future-token leakage check.
- Multi-head attention.
- Simplified decoder block.
- Qwen3-0.6B configuration inspection.
- Prompt suite: general, summarisation, JSON, uncertainty, synthetic medical safety.
- Optional TinyStories and WikiText-2 experiments.
- Temperature, latency, and token throughput measurements.

### Candidate model
`Qwen/Qwen3-0.6B` for compact inspection/inference. Verify model card and licence before formal use.

### Research questions
- How does causal masking prevent access to future positions?
- How do attention heads combine information?
- How does decoding temperature affect output variation?
- What are the memory and latency constraints of a compact model?

### Limitations
General-language perplexity and synthetic medical prompts do not measure medical correctness or safety.

---

## Day 3 — Mini Transformer implementation

### Goal
Build a small decoder-only Transformer from fundamental components.

### Implementation
- Tiny Shakespeare corpus loading.
- Character vocabulary and encode/decode functions.
- Chronological train/validation split.
- Next-token batches.
- Token and positional embeddings.
- Causal self-attention.
- Multi-head attention.
- Feed-forward layers.
- Residual connections and layer normalisation.
- MiniGPT model and forward pass.
- Cross-entropy loss, gradient-flow and context-window checks.
- Configuration/findings export.

### Default configuration
- Batch size: 32
- Context/block size: 64
- Embedding dimension: 128
- Attention heads: 4
- Transformer layers: 3
- Dropout: 0.1

### Expected outcome
A transparent educational implementation of a small decoder-only Transformer, suitable for understanding architecture and training mechanics.

### Limitation
This is a character-level general-text model, not a medical LLM.

---

## Day 4 — Training and evaluation

### Goal
Train the Day 3 model and understand optimisation, generalisation, and overfitting.

### Implementation
- Rebuild the exact Day 3 architecture.
- Measure initial train/validation loss.
- AdamW training loop.
- Gradient clipping.
- Periodic evaluation.
- Training/validation loss plots.
- Character-level perplexity.
- Best validation checkpoint.
- Compare pre-training and post-training generation.
- Temperature experiments.
- Save model, vocabulary, metadata, loss history, and findings report.

### Default training configuration
- Steps: 2,000 (reduce to 300–500 for an initial CPU run).
- Evaluation interval: 200.
- Evaluation batches: 30.
- Learning rate: 3e-4.
- Weight decay: 1e-2.
- Gradient clip: 1.0.

### Interpretation
- Falling training loss indicates fitting to the training corpus.
- Validation loss helps assess generalisation.
- A widening train/validation gap may indicate overfitting.
- Character-level perplexity is specific to the corpus and tokenizer.

### Limitation
No medical dataset or clinical evaluation is involved.

---

## Day 5 — RAG and Knowledge Graph

### Goal
Build a traceable evidence retrieval prototype and compare lexical, dense, hybrid, and graph retrieval.

### Implementation
- Synthetic evidence corpus with stable document IDs.
- Hand-labelled retrieval queries.
- TF-IDF lexical retrieval.
- Optional Sentence Transformers dense retrieval.
- Reciprocal Rank Fusion hybrid retrieval.
- Recall@K, Precision@K, and MRR.
- Retrieval error inspection.
- NetworkX graph with typed edges.
- KG traversal and evidence IDs.
- Evidence bundle and grounded prompt.
- Out-of-corpus questions and abstention-oriented behaviour.
- Top-k and paraphrase robustness experiments.
- CSV/JSON exports and findings worksheet.

### Research questions
- Does dense retrieval help on paraphrased queries?
- Does hybrid ranking improve retrieval?
- Which questions are better served by graph traversal?
- Can the system preserve evidence IDs into the answer context?

### Limitation
Synthetic corpus and hand-authored labels are retrieval engineering tests, not medical knowledge validation.

---

## Day 6 — Orchestration and safety gateway

### Goal
Build an explicit control layer for routing user requests to narrow tools.

### Implementation
- Typed tool registry.
- RAG and KG toy tools.
- Mock symptom-model and OCR adapters.
- Input safety pre-check.
- Deterministic intent routing.
- Constrained argument construction.
- Allowlisted tool execution.
- Response composer with provenance.
- Independent post-check.
- Routing benchmark.
- Prompt-injection/tool-boundary tests.
- Audit trace and CSV/JSON exports.

### Key design decisions
- No arbitrary Python, SQL, or Cypher execution from model-generated text.
- ML/OCR adapters are mocks until connected to real modules.
- Low-context requests can abstain.
- Tool outputs and evidence IDs should be preserved in traces.
- Safety checks are independent of model self-reported confidence.

### Limitation
The rule-based safety checks and tiny hand-authored routing set are not a comprehensive security or clinical safety system.

---

## Day 7 — Local LLM inference and FastAPI

### Goal
Prepare a compact open-weight model inference path and expose a typed API for the product.

### Implementation
- Model ID/revision/licence checklist.
- Optional Qwen3-0.6B loading.
- Bounded deterministic generation.
- Plain vs evidence-grounded prompt comparison.
- Inference latency measurements.
- Generated `medlm1_api.py`.
- `/health`, `/v1/chat`, `/v1/retrieve`.
- FastAPI TestClient tests.
- React TypeScript API client contract.
- Safety/API test checklist.
- Local Mac virtual environment and Uvicorn instructions.

### Key distinction
The notebook defaults to a mock backend so the API contract can be tested without model download. Mock latency is not LLM inference latency.

### Limitation
The API is a development scaffold. It requires authentication, rate limiting, strict CORS, timeouts, privacy controls, logging, and independent safety services before deployment.

---

## Day 8 — End-to-end evaluation and ablation

### Goal
Compare the retrieval and orchestration components using a fixed synthetic benchmark.

### Conditions
- No retrieval.
- RAG.
- KG.
- Hybrid RAG + KG.

### Metrics and experiments
- Recall@5, Precision@5, MRR.
- Evidence-ID citation precision/recall.
- Unsafe-request block rate.
- Benign false-block rate.
- Routing accuracy.
- Local retrieval/orchestration latency.
- Ablation removing safety-related evidence chunks.
- Retrieval error analysis.
- Optional Day 7 external model endpoint evaluation.
- Consolidated JSON and Markdown report.
- CSV outputs and ZIP bundle.

### Interpretation rule
Retrieval, grounding, safety, routing, and latency measure different properties. Do not combine them into a single “medical intelligence” score. Synthetic benchmark outcomes are not clinical accuracy or safety evidence.

---

## Cross-day architecture progression

```text
Days 1–2: Understand LLMs and Transformer internals
                 │
                 ▼
Days 3–4: Implement and train a miniature Transformer
                 │
                 ▼
Day 5:    Build evidence retrieval and KG lookup
                 │
                 ▼
Day 6:    Add controlled orchestration and safety gates
                 │
                 ▼
Day 7:    Add model inference, FastAPI and UI contract
                 │
                 ▼
Day 8:    Evaluate retrieval, grounding, safety, routing and latency
```

## What has been created versus what has been executed

### Created
Eight separate notebooks were generated, covering the above topics. Static syntax checks were performed on their code cells at creation time. The checks found no syntax errors in those generated notebook cells.

### Not automatically executed
Static syntax validation is not equivalent to running the notebooks. The notebooks' runtime experiments, model downloads, training, retrieval indexes, metrics, and reports must be generated in the user's Colab or local environment. Do not claim measured results until those runs complete.

### Data and model status
The early notebooks use Tiny Shakespeare, Tiny GPT-2, TinyStories/WikiText optional experiments, or synthetic educational evidence. They do not yet constitute a populated medical knowledge base. A real corpus, source licences, model revision, and Neo4j export must be supplied and validated.

---

## Consolidated research lessons

1. **Model fundamentals:** next-token prediction, attention, causal masking, and decoder-only architecture provide the basis for understanding the base model.
2. **Training discipline:** loss curves, validation splits, checkpointing, and overfitting checks are essential; training loss alone is not enough.
3. **Knowledge architecture:** RAG and KG should remain separate, inspectable services; the LLM should not be the only store of medical facts.
4. **Orchestration:** tool access must be controlled by schemas, allowlists, validation, and audit traces.
5. **Safety:** abstention, source checks, and independent policy controls are necessary; prompt instructions alone are not safeguards.
6. **Productisation:** model inference, retrieval, graph, API, UI, and local packaging are separate deliverables that must be integrated and tested.
7. **Evaluation:** retrieval quality, answer faithfulness, safety, and latency need separate protocols and honest limitations.

## Next phase — Unified final product build

The next phase is to combine these foundations into one coherent implementation:

- dataset manifest and licensed source ingestion;
- PDF/DOCX/CSV/JSON/JSONL extraction, cleaning, chunking, deduplication, and provenance;
- Qdrant vector index and LlamaIndex retrieval layer;
- one-time Neo4j dump restoration and portable node/edge export;
- graph query adapter (Neo4j initially; ArcadeDB only if justified);
- explicit orchestration layer for RAG/KG/ML/OCR/abstention;
- open-weight base model selection;
- curated, de-identified instruction dataset and LoRA/QLoRA fine-tuning;
- local Hugging Face model directory and terminal chat;
- FastAPI backend and React chat UI;
- end-to-end evaluation and research report.

### Final caution
A working prototype is not a clinically validated system. Any future clinical-facing use requires appropriate legal and privacy review, dataset governance, security controls, domain-expert evaluation, prospective validation, and applicable regulatory review.

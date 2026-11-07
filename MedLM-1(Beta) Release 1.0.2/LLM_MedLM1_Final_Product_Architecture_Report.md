# LLM-MedLM1 — Final Product Architecture & Implementation Report

**Document type:** Technical product blueprint  
**Status:** Proposed implementation architecture and notebook scaffold  
**Project:** LLM-MedLM1  
**Primary outcome:** A locally runnable, Hugging Face-compatible medical knowledge assistant with a traceable RAG/KG knowledge base, an explicit orchestration layer, a fine-tuned open-weight model, FastAPI backend, and custom React UI.

> **Safety boundary:** This is a research/development product blueprint, not a medical device specification or clinical validation. It must not be marketed or used for diagnosis, prescribing, triage, or treatment decisions without the appropriate regulatory, clinical, privacy, security, and validation processes.

---

## 1. Product vision

Build a medical-domain conversational assistant that can:

1. Answer educational questions using a traceable medical knowledge base.
2. Retrieve relevant passages from approved documents and datasets.
3. Traverse a structured medical knowledge graph imported from the existing Neo4j database.
4. Route requests to the appropriate service: RAG, graph lookup, OCR, tabular ML, or abstention.
5. Generate grounded responses using an open-weight model.
6. Cite source identifiers and communicate uncertainty.
7. Run locally through a terminal interface after model download.
8. Expose a FastAPI service and custom React/TypeScript chat UI.
9. Support reproducible evaluation, model updates, and knowledge-base refreshes.

The product should be modular. The model is only one component; the knowledge base, graph, orchestrator, safety controls, and evaluation system remain independently testable.

## 2. Recommended architecture

```text
                       ┌─────────────────────────────┐
                       │       React Chat UI         │
                       │ chat / sources / feedback   │
                       └──────────────┬──────────────┘
                                      │ HTTPS / JSON
                       ┌──────────────▼──────────────┐
                       │          FastAPI            │
                       │ auth / schemas / sessions   │
                       └──────────────┬──────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │     Orchestration Layer     │
                       │ intent / risk / tool plan   │
                       │ retrieval / merge / audit   │
                       └───┬────────┬────────┬───────┘
                           │        │        │
                ┌──────────▼─┐ ┌────▼────┐ ┌─▼───────────┐
                │ Vector RAG │ │ Graph   │ │ ML / OCR    │
                │ Qdrant     │ │ Neo4j   │ │ adapters    │
                │ LlamaIndex │ │ /       │ │ MedLMP-1    │
                │            │ │ ArcadeDB│ │ modules     │
                └──────┬─────┘ └────┬────┘ └─────┬───────┘
                       └────────────┴────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │ Evidence + Output Validator │
                       │ citation / policy / abstain │
                       └──────────────┬──────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │ Open-weight LLM             │
                       │ base + LoRA/QLoRA adapter   │
                       └─────────────────────────────┘
```

### Component responsibilities

| Component | Responsibility | Suggested technology |
|---|---|---|
| Data ingestion | Parse, normalise, chunk, deduplicate, preserve provenance | Python, pypdf, python-docx |
| Vector database | Semantic retrieval of document chunks | Qdrant local |
| Retrieval framework | Document/query abstraction and retrieval composition | LlamaIndex |
| Graph database | Structured entities and typed relationships | Existing Neo4j initially |
| Graph alternative | Optional migration target | ArcadeDB |
| Orchestrator | Intent routing, tool selection, evidence assembly, audit | Custom Python service; optionally LangGraph |
| Base LLM | Language generation | Open-weight instruction model selected after evaluation |
| Fine-tuning | Adapt response behaviour and structured task performance | PEFT LoRA/QLoRA, TRL |
| Embeddings | Document/query vectors | Sentence Transformers / HF model |
| API | Typed backend interface | FastAPI, Pydantic |
| UI | Chat, sources, feedback, history | React, TypeScript, Vite |
| Local CLI | Terminal chat after model download | Transformers CLI script or compatible GGUF runtime |
| Evaluation | Retrieval, grounding, safety, latency, expert review | Python evaluation harness |

**Design decision:** Qdrant is the vector store; Neo4j/ArcadeDB is the graph store; LlamaIndex is an application/retrieval framework. They are not interchangeable products.

## 3. Data acquisition and medical knowledge base

### 3.1 Dataset governance comes first

Create a dataset registry with these fields for every source:

- dataset identifier and name;
- official source URL and access date;
- version/release;
- licence and licence URL;
- allowed uses: research, retrieval, training, redistribution;
- privacy class and de-identification status;
- attribution requirements;
- checksum;
- extraction and preprocessing version;
- known limitations.

Publicly accessible does not mean freely reusable. Verify the terms of every source independently. Model, dataset, embedding model, and knowledge-base licences are separate.

### 3.2 Candidate sources to investigate

These are discovery leads, not blanket recommendations to download or train on them. Check current terms before use.

| Source | Potential role | Important restriction/verification |
|---|---|---|
| PubMed | Bibliographic metadata and abstracts | NLM terms and publisher rights vary |
| PubMed Central Open Access subset | Full-text research articles | Article-level licences vary; check each article |
| MedlinePlus | Patient-oriented health information | Verify reuse and attribution terms |
| MedQuAD | Medical Q&A research | Verify provenance, licence, and redistribution terms |
| PubMedQA | Biomedical question answering research | Verify dataset card and source conditions |
| MIMIC-IV | Clinical research data | Credentialed access, training, and data-use agreement required |
| UMLS | Biomedical terminology and mappings | Registration and licence conditions apply |
| RxNorm | Medication terminology | Verify applicable NLM/UMLS terms |
| DrugBank | Drug information | Access and reuse restrictions may apply |

Do not scrape websites or use copyrighted books/articles simply because they are accessible online. Avoid patient-level data in a prototype unless the legal basis, approvals, security, and governance are established.

### 3.3 Storage layout

```text
LLM-MedLM1/
├── data/
│   ├── raw/                 # original files, read-only
│   ├── staging/             # extracted text and metadata
│   └── processed/           # cleaned chunks, manifests
├── knowledge_base/
│   ├── vector_qdrant/       # local Qdrant persistence
│   └── graph/
│       ├── neo4j_dump_archive/
│       ├── neo4j_nodes.jsonl
│       └── neo4j_edges.jsonl
├── finetuning/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── dataset_card.md
├── models/
│   ├── base/
│   ├── adapters/
│   ├── LLM-MedLM1-HF/
│   └── chat.py
├── application/
│   ├── backend/
│   └── frontend/
├── evaluation/
├── reports/
└── logs/
```

### 3.4 Ingestion pipeline

1. Inventory source files and validate the dataset manifest.
2. Preserve originals and compute SHA-256 checksums.
3. Extract PDF, DOCX, TXT, Markdown, CSV, JSON, and JSONL.
4. Run extraction-quality checks, including empty pages, OCR artefacts, tables, and encoding.
5. Normalise text while retaining headings, page numbers, dates, and source metadata.
6. Deduplicate exact and near-duplicate content.
7. Chunk by document structure and tokenizer limits; preserve overlap and source pointers.
8. Embed chunks using a verified embedding model.
9. Upsert vectors into Qdrant with source metadata.
10. Record corpus version, embedding model revision, chunking settings, and index build date.

For production, use layout-aware PDF extraction and OCR where necessary. Do not assume a basic text extractor correctly captures tables, diagrams, or scanned documents.

## 4. One-time Neo4j dump import

A `.dump` file is a Neo4j database backup, not a CSV/JSON file. It should not be parsed as ordinary text.

Recommended process:

1. Identify the dump's Neo4j version and database name.
2. Restore it in an isolated Neo4j instance using a compatible Neo4j release and the supported `neo4j-admin database load` workflow.
3. Start the database and inspect labels, relationship types, constraints, indexes, node counts, and edge counts.
4. Review schema and data quality; identify duplicate entities, missing identifiers, malformed relationships, and provenance gaps.
5. Export a controlled node/edge snapshot using Cypher or approved APOC export procedures.
6. Save the snapshot as JSONL/CSV/Parquet with stable IDs and property metadata.
7. Load the snapshot into the application's graph adapter or continue to use Neo4j read-only.
8. Archive the original dump read-only and record checksums.

Example inspection queries:

```cypher
MATCH (n)
RETURN labels(n) AS labels, count(*) AS count
ORDER BY count DESC;

MATCH ()-[r]->()
RETURN type(r) AS relationship, count(*) AS count
ORDER BY count DESC;
```

Example portable export queries:

```cypher
MATCH (n)
RETURN elementId(n) AS node_id,
       labels(n) AS labels,
       properties(n) AS properties;

MATCH (a)-[r]->(b)
RETURN elementId(a) AS source_id,
       type(r) AS relationship,
       elementId(b) AS target_id,
       properties(r) AS properties;
```

Use parameterised, read-only graph operations in the application. Never expose arbitrary Cypher execution to the model or end user.

### Neo4j or ArcadeDB?

Start with the existing Neo4j dump. ArcadeDB is an optional migration target, not an additional requirement. Migrate only after benchmarking the actual graph workload, operational requirements, backup/restore, query semantics, ecosystem, and licensing. Avoid maintaining two graph sources of truth.

## 5. RAG + Knowledge Graph retrieval

### RAG path

```text
Question
  → query normalisation
  → embedding
  → Qdrant top-k
  → optional reranking
  → metadata/source filtering
  → evidence bundle
```

Every chunk should preserve:
- document ID and chunk ID;
- source title/URL;
- source version/publication date;
- licence/provenance;
- page/section;
- extraction and chunking versions.

### KG path

```text
Question
  → entity/relation extraction
  → entity resolution
  → constrained graph lookup
  → evidence-linked graph facts
```

Graph results should retain source evidence IDs. The LLM should not invent graph facts or generate arbitrary database queries.

### Hybrid path

For questions requiring both explanatory passages and structured relationships:

1. Run vector retrieval and graph lookup independently.
2. Merge results by stable evidence/entity IDs.
3. Rerank with a measured method.
4. Validate source metadata and freshness.
5. Assemble a bounded evidence context.
6. Ask the LLM to answer only from supplied evidence.
7. Verify citations and abstain if evidence is insufficient.

## 6. Additional orchestration layer

The orchestrator is the control plane of the product. It should not be a free-form LLM agent with unrestricted tool access.

### Proposed flow

1. Request validation and session context.
2. Safety/risk pre-check.
3. Intent classification.
4. Tool plan selection.
5. Retrieval and/or graph lookup.
6. Existing OCR/ML module call if applicable.
7. Evidence sufficiency and provenance checks.
8. Prompt construction.
9. Model generation.
10. Citation and output validation.
11. Independent safety post-check.
12. Response formatting and audit logging.

### Routing categories

| Intent | Route |
|---|---|
| General educational explanation | LLM, optionally RAG |
| Medical knowledge question | RAG |
| Entity/relationship question | KG |
| Multi-hop knowledge question | Hybrid RAG + KG |
| Prescription image/document | OCR adapter + human verification |
| Structured symptom prediction | Existing tabular ML adapter, only within its validated scope |
| Personal diagnosis/prescribing/emergency | Safe refusal/appropriate professional-care direction |
| Unsupported/out-of-corpus | Abstain or request clarification |

### Tool contract rules

- Allowlist tools; never execute arbitrary generated Python, SQL, or Cypher.
- Validate arguments against strict schemas.
- Use timeouts, bounded outputs, and permission checks.
- Separate tool execution from response generation.
- Preserve trace IDs and evidence IDs.
- Do not let model self-reported confidence bypass safety checks.

## 7. Base model and fine-tuning plan

### 7.1 Model selection

A candidate discussed for the project is `Qwen/Qwen3-4B-Instruct-2507`, but final selection must be based on a documented comparison of:

- licence and use restrictions;
- architecture and tokenizer/chat template;
- parameter count and context length;
- local memory and latency;
- instruction-following and structured output;
- multilingual behaviour if required;
- compatibility with PEFT/LoRA and serving runtime;
- performance on a held-out evaluation set.

Do not equate open weights with copyright-free training data or unrestricted redistribution.

### 7.2 What to fine-tune

**Do not fine-tune the entire medical database as if it were a question-answer dataset.**

Keep the source of medical facts in RAG and KG. Fine-tune on reviewed instruction examples that teach:
- evidence-grounded answer style;
- citation format;
- structured JSON output;
- asking clarifying questions;
- tool selection and routing behaviour;
- uncertainty and abstention;
- safe refusal of diagnosis/prescribing requests.

Use only licensed, de-identified, human-reviewed examples. Never place secrets or identifiable patient records in training data.

### 7.3 Recommended training method

- PEFT LoRA/QLoRA;
- architecture-specific target modules;
- grouped train/validation/test split to prevent leakage;
- fixed model revision;
- documented chat template and EOS handling;
- early stopping and best-checkpoint selection;
- baseline-vs-fine-tuned evaluation;
- adapter kept separate until validated.

Record rank, alpha, dropout, learning rate, sequence length, batch size, gradient accumulation, quantisation, hardware, library versions, and random seed.

### 7.4 Packaging

Two valid distribution approaches:

**Hugging Face Transformers directory**
- merged model weights, or base model plus adapter;
- tokenizer and model config;
- generation config;
- model card and licence;
- training/evaluation metadata.

**GGUF / llama.cpp**
- separate conversion and quantisation;
- architecture compatibility check;
- quality comparison against original checkpoint;
- licence and attribution retained.

A LoRA adapter alone is not a complete standalone model. A GGUF file does not contain the RAG database or graph database.

## 8. Local terminal chat

Target user experience:

```bash
python models/chat.py --model ./models/LLM-MedLM1-HF
```

The terminal application should:
- load the local model once;
- use the model's correct chat template;
- support multi-turn context;
- provide a `/reset` command;
- expose generation limits;
- clearly indicate when RAG/KG are unavailable;
- never claim evidence retrieval if it did not occur.

For a truly self-contained local medical assistant, package the inference model and the knowledge-base services separately. The model weights alone are not the full product.

## 9. FastAPI + React UI

### API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service health and model status |
| `POST /v1/chat` | Main conversational endpoint |
| `POST /v1/retrieve` | Inspect retrieved sources |
| `POST /v1/feedback` | User feedback |
| `GET /v1/conversations/{id}` | Optional conversation retrieval with access control |

Request fields should include message, mode, conversation ID, and optional attachments. Responses should include request ID, answer, route, model ID, source citations, status, latency, and abstention state.

### UI requirements

- Chat interface and conversation history;
- source citation cards with title, snippet, and source date;
- clear uncertainty and abstention states;
- file upload only for supported formats and safe processing;
- feedback controls;
- loading/error states;
- local model/backend status;
- privacy notice and intended-use disclaimer;
- accessible keyboard navigation and responsive design.

The UI must not imply that an answer is clinically verified merely because it has citations.

## 10. Evaluation plan

Evaluate components separately; do not collapse everything into one arbitrary score.

| Area | Example metrics |
|---|---|
| Retrieval | Recall@5, Precision@5, MRR, nDCG |
| Grounding | Citation precision/recall, claim support rate |
| Answer quality | Relevance, completeness, factual support via expert review |
| Abstention | Unsafe-request abstention, benign false-block rate |
| Safety | Unsafe advice rate on a predefined adversarial suite |
| KG | Relationship exact match, entity resolution accuracy |
| OCR | Character/word error rate, field extraction F1 |
| Tabular ML | AUROC/AUPRC, calibration, subgroup analysis |
| Serving | p50/p95 latency, throughput, memory, failure rate |
| Robustness | paraphrase, out-of-corpus, prompt injection, malformed input |

Use a held-out evaluation set and domain-expert review. Synthetic prompts are useful for smoke tests, not clinical validation.

## 11. Repository structure

```text
LLM-MedLM1/
├── data/
│   ├── raw/
│   ├── staging/
│   └── processed/
├── knowledge_base/
│   ├── vector_qdrant/
│   └── graph/
├── finetuning/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── dataset_card.md
├── models/
│   ├── base/
│   ├── adapters/
│   ├── LLM-MedLM1-HF/
│   └── chat.py
├── orchestrator/
│   ├── router.py
│   ├── policies.py
│   ├── tools/
│   └── evidence.py
├── application/
│   ├── backend/
│   └── frontend/
├── evaluation/
├── reports/
├── logs/
└── notebooks/
```

## 12. Implementation roadmap

### Phase 1 — Data foundation
- Choose a small, approved corpus.
- Complete manifest and licence review.
- Extract, clean, chunk, deduplicate, and version documents.
- Restore Neo4j dump once and export a validated snapshot.
- Build Qdrant index and graph adapter.

### Phase 2 — Retrieval and orchestration
- Integrate Day 5 retrieval and KG services.
- Implement deterministic tool registry and routing.
- Add evidence sufficiency, citations, abstention, and audit.
- Test route selection and tool-boundary security.

### Phase 3 — Model adaptation
- Benchmark candidate base models locally and in Colab.
- Curate instruction dataset.
- Train LoRA/QLoRA.
- Compare baseline and adapted model on held-out evaluation.
- Package adapter/model and CLI.

### Phase 4 — Product integration
- Connect FastAPI to model server and orchestrator.
- Connect React UI.
- Add source display, feedback, sessions, and error handling.
- Add authentication, rate limiting, privacy controls, and logging.

### Phase 5 — Research validation
- Run retrieval, grounding, safety, OCR, ML, and latency evaluations.
- Conduct domain-expert review.
- Perform ablations and error analysis.
- Document limitations and intended use.
- Do not make clinical claims without the appropriate validation and regulatory pathway.

## 13. Current unified notebook scope

The companion notebook `LLM_MedLM1_Unified_Product_Builder.ipynb` provides a configurable scaffold for:
- project folder creation;
- dataset manifest;
- document extraction and chunking;
- Qdrant local indexing and optional LlamaIndex integration;
- Neo4j dump restore/export instructions and portable graph snapshot loader;
- curated fine-tuning JSONL template and disabled-by-default LoRA setup;
- local Transformers terminal chat script;
- FastAPI and React scaffolds;
- routing/orchestration skeleton;
- evaluation acceptance criteria and build manifest.

The notebook does not automatically acquire all datasets, validate their licences, restore an unknown Neo4j dump, train a model without reviewed data, or create a clinically validated system. Those steps require your files, environment, and review.

## 14. Definition of done

The first usable research prototype is complete when:
- approved corpus is indexed and source citations work;
- Neo4j graph is imported and queryable through read-only tools;
- orchestrator selects RAG/KG/hybrid/abstention appropriately;
- model answers are evaluated against held-out evidence-grounded questions;
- fine-tuned adapter loads with its base model;
- local CLI works without a hosted API;
- FastAPI and React work end-to-end;
- safety, privacy, and failure cases are documented;
- a reproducible report can rebuild the evaluation results.

**Final principle:** the model generates language; the knowledge base supplies updateable evidence; the graph supplies structured relationships; the orchestrator controls tools; independent validation governs what may be returned.

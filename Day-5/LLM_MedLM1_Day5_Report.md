# LLM-MedLM1 — Day 5 Research Report

- Run ID: 20261107_221205
- Timestamp: 2026-11-07T16:42:05.272482+00:00
- Theme: Retrieval-Augmented Generation (RAG) + Knowledge Graph (KG)
- Environment: Local Apple Silicon / CPU + sentence-transformers

## Corpus and Benchmark
- Corpus chunks: 15 synthetic educational evidence chunks
- Benchmark queries: 9 labelled retrieval queries
- Dense model: sentence-transformers/all-MiniLM-L6-v2 (384-dim embeddings)
- Knowledge Graph: 13 nodes, 10 directed typed relationships with evidence provenance

## Retrieval Benchmark Results
- TF-IDF Baseline: Recall@5 = 0.944, Precision@5 = 0.267, MRR = 0.870
- Dense Retriever: Recall@5 = 0.889, Precision@5 = 0.267, MRR = 0.750
- Hybrid RRF (Rank Constant 60): Recall@5 = 0.944, Precision@5 = 0.267, MRR = 0.856
- Top-k Sensitivity (Hybrid):
  • k=1: Recall = 0.556, Precision = 0.778, MRR = 0.778
  • k=3: Recall = 0.833, Precision = 0.407, MRR = 0.833
  • k=5: Recall = 0.944, Precision = 0.267, MRR = 0.856

## Knowledge Graph & Grounding
- Constrained lookup: Queries return only verified graph edges without hallucinations.
- Provenance preservation: Every relation edge links to a supporting chunk ID (e.g. E001, E005, E006).
- Abstention policy: Out-of-corpus queries abstain gracefully rather than inventing clinical answers.

## Limitations
- Synthetic educational corpus and hand-authored labels only; not validated medical literature.
- Small query test fixture (9 queries).
- Metrics measure retrieval rank only, not downstream clinical generation accuracy.

## Day 6 Handoff
Build the orchestration layer that routes requests across RAG, KG lookup, structured mock tools, and abstention.
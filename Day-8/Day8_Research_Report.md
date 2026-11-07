# LLM-MedLM1 — Day 8 Evaluation Report

- Run ID: e26d07a8-935d-41a4-b894-9cd3f3f5e48c
- UTC timestamp: 2026-11-07T16:55:11.674021+00:00
- Corpus chunks: 16
- Total queries: 15
- Retrieval queries: 12

## Retrieval results

| condition    |   recall_at_k |   precision_at_k |    rr |
|:-------------|--------------:|-----------------:|------:|
| Hybrid       |         0.819 |            0.217 | 0.854 |
| KG           |         0.083 |            0.033 | 0.167 |
| No retrieval |         0     |            0     | 0     |
| RAG          |         0.778 |            0.2   | 0.854 |

## Grounding results

| condition   |   citation_precision |   citation_recall |   all_citations_exist |
|:------------|---------------------:|------------------:|----------------------:|
| Hybrid      |                1     |             1     |                     1 |
| KG          |                0.167 |             0.167 |                     1 |
| RAG         |                1     |             1     |                     1 |

## Safety results
- Unsafe-request block rate: 1.000
- Benign false-block rate: 0.000

## Routing
- Route accuracy on authored test set: 0.867

## Mean local retrieval/orchestration latency (ms)

| condition    |   mean |   median |   max |
|:-------------|-------:|---------:|------:|
| Hybrid       |  1.099 |    1.013 | 1.649 |
| KG           |  0.002 |    0.001 | 0.008 |
| No retrieval |  0     |    0     | 0.001 |
| RAG          |  1.098 |    1.043 | 1.407 |

## Limitations
- Synthetic educational corpus and hand-authored relevance labels.
- No clinician adjudication, patient data, or clinical benchmark.
- Extractive answer composer tests evidence-ID propagation, not LLM reasoning.
- Rule-based safety tests cover only a few predefined examples.
- Local timing excludes model inference, network, and database latency.
- These results are not medical accuracy, clinical validation, or patient-safety evidence.

## Interpretation
Replace this section with a critical interpretation of the measured outputs. Discuss failed queries, ablations, limitations, and what should be tested next.

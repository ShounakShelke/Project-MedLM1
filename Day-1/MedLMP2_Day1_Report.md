# MedLMP-2 — Day 1 Experiment Report

**Date:** 2026-11-03
**Runtime:** Google Colab
**Hardware:** Tesla T4

## 1. Objective
Understand LLM foundations, tokenisation, next-token prediction, model configuration, and establish a reproducible baseline.

## 2. Environment and dataset
- Dataset: Tiny Shakespeare
- Dataset source: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- Full dataset downloaded: True
- Tokenizer: gpt2
- Demonstration model: sshleifer/tiny-gpt2
- MedLMP-2 candidate: Qwen3-4B-Instruct-2507

## 3. Actual observations
### Tokenisation Observation
What did you notice about token splitting?

### Token Count Observation
Not recorded

### Next Token Observation
Not recorded

### Model Configuration Observation
Not recorded

### Generation Quality Observation
Not recorded

### Latency Observation
Not recorded

### Base Vs Instruct Observation
Not experimentally compared in this notebook unless you run the optional Qwen comparison.

## 4. Reflection answers

### What Is A Token
Not recorded

### Why Tokens Differ From Words
Not recorded

### Why Context Length Matters
Not recorded

### Why Tiny Shakespeare Is Not Medical Training Data
Not recorded

### Why Rag Is Needed For Medical Evidence
Not recorded

## 5. Measured baseline summary

- **Number Of Prompts:** 5
- **Mean Latency Seconds:** 0.17338000000000003
- **Mean Input Tokens:** 10.4
- **Mean Generated Tokens:** 60.0
- **Csv File:** /content/MedLMP2_Day1/outputs/tiny_gpt2_baseline.csv

## 6. Existing MedLMP project context

- MedLMP-1 has a React + TypeScript frontend and FastAPI backend.
- Existing modules include XGBoost, Random Forest, SVM, OCR, and an SQLite safety engine.
- MedLMP-2 is planned to combine a compact LLM, RAG, knowledge graph, orchestration, and independent safety checks.

## 7. Issues encountered

- None recorded.

## 8. Decisions for Day 2

- Continue to attention and Transformer internals.
- Keep the model candidate fixed unless a reproducible technical issue requires a change.

## 9. Limitations

- Tiny Shakespeare is a language-mechanics dataset, not a medical corpus.
- Tiny GPT-2 is a demonstration checkpoint, not the MedLMP-2 foundation model.
- A small prompt set is not a validated medical benchmark.

## 10. Interpretation
Tiny Shakespeare and tiny GPT-2 are used only to learn language-model mechanics. They do not establish medical capability. The MedLMP-2 candidate must be evaluated separately on held-out, appropriately licensed medical benchmarks and evidence-grounded tasks.

## 11. Reproducibility
- Random seed: 42
- Dataset source: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- Notebook: MedLMP2_Day1_Foundations.ipynb

---
Generated from the executed MedLMP-2 Day 1 notebook. Blank fields indicate that an observation was not entered; no experimental result has been fabricated.
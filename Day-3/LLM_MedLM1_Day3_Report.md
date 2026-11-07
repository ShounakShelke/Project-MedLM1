# LLM-MedLM1 — Day 3 Research Report

- Run ID: 20261107_154905
- Timestamp: 2026-11-07T15:49:54.752650+00:00
- Device: cuda
- Dataset: Tiny Shakespeare character corpus

## Dataset
- Characters: 1,115,394
- Vocabulary size: 65
- Training characters: 1,003,854
- Validation characters: 111,540

## Architecture
- Embedding dimension: 128
- Attention heads: 4
- Decoder layers: 3
- Context length: 64
- Parameter count: 618,817
- Maximum future attention weight: 0.000e+00

## Forward pass
- Logits shape: [32, 64, 65]
- Initial batch loss: 4.385828
- Gradient check passed: True

## Interpretation
Complete day3_findings.json after reviewing the implementation and outputs.

## Limitations
- Small character-level educational model, not a pretrained foundation model.
- Day 3 verifies the forward path; it does not claim trained language quality.
- Shakespeare is not medical data.
- Finite loss does not establish useful generation or medical reliability.

## Day 4 handoff
Train this same architecture, track training and validation loss, generate text samples, and investigate overfitting.
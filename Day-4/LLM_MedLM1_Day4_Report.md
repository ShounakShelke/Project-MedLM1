# LLM-MedLM1 — Day 4 Training Report

- Run ID: 20261107_155350
- Timestamp: 2026-11-07T15:56:43.414013+00:00
- Device: cuda
- Dataset checksum: 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed

## Architecture
- Parameters: 618,817
- Embedding dimension: 128
- Attention heads: 4
- Decoder layers: 3
- Context length: 64

## Training configuration
- Steps: 2000
- Batch size: 32
- Learning rate: 0.0003
- Training time: 0.89 minutes
- Steps/second: 37.641532065993765

## Measured results
- Baseline train loss: 4.37015
- Baseline validation loss: 4.36947
- Best train loss: 1.82842
- Best validation loss: 1.93588
- Best checkpoint step: 2000
- Train–validation gap at best: 0.10746
- Best validation character-level perplexity: 6.930

## Interpretation
Complete manual_findings.json with observations from the curves and generated samples.

## Limitations
- Tiny Shakespeare is a small general-language educational corpus, not medical data.
- Character-level perplexity is tokenizer- and dataset-specific.
- One training run is exploratory and does not establish generalisation broadly.
- Sample quality is qualitative and not a formal human evaluation.

## Next step
Preserve this baseline. Day 5 should explore pretrained-model adaptation and supervised fine-tuning concepts, not claim the miniature model is medically useful.
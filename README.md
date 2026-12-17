# lora-ticket-triage

A small, reproducible LoRA fine-tuning project built with Hugging Face `transformers` and `peft`.
It fine-tunes a small causal LM to turn a free-text support ticket into a JSON triage object:

```json
{"category": "billing|bug|feature_request|account_access|shipping", "priority": "low|medium|high|urgent", "product": "<product name>"}
```

The point is the workflow, end to end: synthetic data, parameter-efficient fine-tuning, and a before/after
evaluation on **held-out phrasings** (templates never seen in training), scored by JSON validity and per-field accuracy.

## Layout

| File | What it does |
|---|---|
| `triage/data.py` | Seeded synthetic ticket generator. 10 phrasings per category for training, 3 different ones per category held out for evaluation. |
| `triage/train.py` | LoRA fine-tune (PEFT, rank 8 on q/k/v/o projections) with a plain PyTorch loop. Loss is computed on the JSON answer only. Uses MPS/CUDA/CPU. |
| `triage/evaluate.py` | Greedy-decodes base vs LoRA model on the held-out set and writes a results JSON. |
| `triage/scoring.py` | Extracts the first JSON object from the output and scores it against the gold label. |
| `tests/` | Unit tests for data generation (reproducibility, no template leakage) and scoring. |
| `results/` | Raw results and the training log from the runs below. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m triage.train --out adapter_qwen          # about 100 s on an Apple-silicon laptop (MPS)
python -m triage.evaluate --adapter adapter_qwen --out results/qwen2.5-0.5b.json
```

## Results (100 held-out tickets, greedy decoding, seed 7)

| Model | Variant | JSON valid | Exact match (all 3 fields) | category | priority | product |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | base (zero-shot) | 1.00 | 0.00 | 0.00 | 0.00 | 0.09 |
| Qwen2.5-0.5B-Instruct | **LoRA, 2 epochs, 600 training tickets** | 1.00 | **0.71** | 0.98 | 0.73 | 0.99 |
| SmolLM2-135M-Instruct | base (zero-shot) | 0.19 | 0.00 | 0.00 | 0.00 | 0.05 |
| SmolLM2-135M-Instruct | LoRA, 3 epochs | 1.00 | 0.10 | 0.32 | 0.46 | 1.00 |

Notes, so the numbers are read correctly:

- The zero-shot base model returns valid JSON but with free-form labels ("Technical Support", "High") and an empty
  product, so it scores about zero against this fixed label set. That is a label-schema problem, which is exactly what
  fine-tuning fixes; it does not say the base model is bad at language.
- The 135M model learns the format and the product name but does not generalise category/priority to new phrasing.
  The 0.5B model does (category 0.98). Priority is the weakest field (0.73) on the held-out cue sentences.
- The data is synthetic and templated, so treat this as a demonstration of the fine-tune/evaluate loop, not as a
  benchmark. Results are from a single seed.
- On MPS, batched left-padded generation returned empty strings, so `evaluate.py` runs on CPU by default (`--device`).

Single run, one machine; to reproduce, use the commands above (training time and last-digit results can vary by backend).

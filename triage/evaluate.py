"""Compare the base model with the LoRA-tuned model on held-out ticket phrasings.

    python -m triage.evaluate --adapter adapter --out results.json
"""
from __future__ import annotations

import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import data
from .scoring import score


@torch.no_grad()
def generate(model, tok, texts, dev, max_new=48, bs=16):
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(texts), bs):
        enc = tok([data.prompt(t) for t in texts[i : i + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--device", default="cpu", help="cpu by default: batched left-padded generation returned empty strings on MPS")
    a = ap.parse_args()

    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _, ev = data.build(n_eval=a.n_eval, seed=a.seed)
    texts, labels = [e["text"] for e in ev], [e["label"] for e in ev]

    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    base_out = generate(base, tok, texts, dev)
    tuned = PeftModel.from_pretrained(base, a.adapter).eval()
    tuned_out = generate(tuned, tok, texts, dev)

    res = {"model": a.model, "base": score(base_out, labels), "lora": score(tuned_out, labels),
           "samples": [{"text": t, "gold": l, "base": b, "lora": o} for t, l, b, o in list(zip(texts, labels, base_out, tuned_out))[:5]]}
    json.dump(res, open(a.out, "w"), indent=2)
    for k in ("base", "lora"):
        print(k, json.dumps(res[k]))


if __name__ == "__main__":
    main()

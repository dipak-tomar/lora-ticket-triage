"""LoRA fine-tune a small causal LM on the synthetic ticket-triage task.

    python -m triage.train --model Qwen/Qwen2.5-0.5B-Instruct --out adapter
"""
from __future__ import annotations

import argparse
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import data


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, ex, max_len=192):
    p = tok(data.prompt(ex["text"]), add_special_tokens=False)["input_ids"]
    t = tok(data.target(ex["label"]), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + t)[:max_len]
    labels = ([-100] * len(p) + t)[:max_len]  # loss only on the JSON answer
    return ids, labels


def batches(examples, tok, bs, rng):
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        enc = [encode(tok, examples[j]) for j in idx[i : i + bs]]
        width = max(len(e[0]) for e in enc)
        ids = torch.full((len(enc), width), tok.pad_token_id)
        lab = torch.full((len(enc), width), -100)
        att = torch.zeros((len(enc), width), dtype=torch.long)
        for r, (a, b) in enumerate(enc):
            ids[r, : len(a)] = torch.tensor(a)
            lab[r, : len(b)] = torch.tensor(b)
            att[r, : len(a)] = 1
        yield ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="adapter")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = device()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg).to(dev)
    model.print_trainable_parameters()

    train, _ = data.build(n_train=a.n_train, seed=a.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    model.train()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        for ids, att, lab in batches(train, tok, a.bs, rng):
            loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.save_pretrained(a.out)
    print(f"saved LoRA adapter to {a.out} after {time.time() - t0:.0f}s on {dev}")


if __name__ == "__main__":
    main()

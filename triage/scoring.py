"""Parse model output and score it against the gold label."""
from __future__ import annotations

import json

FIELDS = ("category", "priority", "product")


def parse(output: str):
    """Return the first JSON object found in the text, or None if it is not valid JSON."""
    start = output.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(output)):
        if output[i] == "{":
            depth += 1
        elif output[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(output[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def score(outputs: list[str], labels: list[dict]) -> dict:
    n = len(labels)
    valid = 0
    field_hits = {f: 0 for f in FIELDS}
    exact = 0
    for out, gold in zip(outputs, labels):
        obj = parse(out)
        if obj is None:
            continue
        valid += 1
        hits = [obj.get(f) == gold[f] for f in FIELDS]
        for f, h in zip(FIELDS, hits):
            field_hits[f] += h
        exact += all(hits)
    return {
        "n": n,
        "json_valid": valid / n,
        "exact_match": exact / n,
        **{f"{f}_acc": field_hits[f] / n for f in FIELDS},
    }

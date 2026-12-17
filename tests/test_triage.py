import json

from triage import data
from triage.scoring import parse, score


def test_build_is_reproducible():
    a = data.build(20, 5, seed=1)
    b = data.build(20, 5, seed=1)
    assert a == b


def test_eval_templates_not_in_train():
    train_texts = " ".join(e["text"] for e in data.build(300, 0)[0])
    for sentences in data.HELD_OUT.values():
        for s in sentences:
            stem = s.split("{p}")[0]
            if len(stem) > 12:
                assert stem not in train_texts


def test_labels_are_valid():
    train, ev = data.build(50, 50)
    for e in train + ev:
        assert e["label"]["category"] in data.CATEGORIES
        assert e["label"]["priority"] in data.PRIORITIES
        assert e["label"]["product"] in data.PRODUCTS
        assert e["label"]["product"] in e["text"]


def test_parse_handles_noise():
    assert parse('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse("no json here") is None
    assert parse('{"a": ') is None


def test_score():
    gold = [{"category": "bug", "priority": "low", "product": "Atlas CRM"}] * 2
    good = json.dumps(gold[0])
    res = score([good, "garbage"], gold)
    assert res["json_valid"] == 0.5 and res["exact_match"] == 0.5 and res["category_acc"] == 0.5

import json
import re
import string

rows = [json.loads(l) for l in open("reader_outputs.jsonl")]


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def correct(r):
    a = normalize(r["answer"])
    return bool(a) and any(normalize(g) == a or normalize(g) in a or a in normalize(g) for g in r["answers"])


def summarize(split, thr):
    a = [r for r in rows if r["split"] == split and r["kind"] == "answerable"]
    u = [r for r in rows if r["split"] == split and r["kind"] == "unanswerable"]
    refuse = lambda r: r["margin"] < thr
    ok = sum(correct(r) and not refuse(r) for r in a) / len(a)
    wrong_refuse = sum(refuse(r) for r in a) / len(a)
    good_refuse = sum(refuse(r) for r in u) / len(u)
    return {
        "answerable_correct": ok,
        "answerable_wrongly_refused": wrong_refuse,
        "unanswerable_correctly_refused": good_refuse,
        "unanswerable_hallucinated": 1 - good_refuse,
        "balanced": (ok + good_refuse) / 2,
    }


grid = [x / 2 for x in range(-12, 13)]
best_thr = max(grid, key=lambda t: summarize("dev", t)["balanced"])

answerable_test = [r for r in rows if r["split"] == "test" and r["kind"] == "answerable"]
good = [r for r in answerable_test if correct(r) and r["margin"] >= best_thr]
report = {
    "margin_threshold_picked_on_dev": best_thr,
    "test_no_threshold": summarize("test", float("-inf")),
    "test_native_null_rule": summarize("test", 0.0),
    "test_with_dev_threshold": summarize("test", best_thr),
    "answer_comes_from_gold_passage": sum(r["answer_passage"] == r["gold_passage"] for r in good) / max(len(good), 1),
    "tradeoff_on_test": {str(t): summarize("test", t) for t in [-4, -2, 0, 2, 4]},
}
json.dump(report, open("results_reader.json", "w"), indent=2)
print(json.dumps({k: v for k, v in report.items() if k != "tradeoff_on_test"}, indent=2))
for t, v in report["tradeoff_on_test"].items():
    print(t, {k: round(x, 3) for k, x in v.items()})

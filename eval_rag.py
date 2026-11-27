import json
import re
import string

rows = [json.loads(l) for l in open("generations.jsonl")]


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def refused(r):
    return "don't know" in r["output"].lower() or "do not know" in r["output"].lower()


def correct(r):
    out = normalize(r["output"])
    return any(normalize(a) in out for a in r["answers"])


def cited_gold(r):
    m = re.findall(r"\[(\d+)\]", r["output"])
    return bool(m) and r["retrieved"][int(m[0]) - 1 if 0 < int(m[0]) <= len(r["retrieved"]) else 0] == r["gold_passage"]


def summarize(split, thr):
    a = [r for r in rows if r["split"] == split and r["kind"] == "answerable"]
    u = [r for r in rows if r["split"] == split and r["kind"] == "unanswerable"]
    ref = lambda r: refused(r) or r["top_dense"] < thr
    ans_ok = sum(correct(r) and not ref(r) for r in a) / len(a)
    ans_refused = sum(ref(r) for r in a) / len(a)
    un_refused = sum(ref(r) for r in u) / len(u)
    return {
        "answerable_correct": ans_ok,
        "answerable_wrongly_refused": ans_refused,
        "unanswerable_correctly_refused": un_refused,
        "unanswerable_hallucinated": 1 - un_refused,
        "balanced": (ans_ok + un_refused) / 2,
    }


retrieval_hit = {
    split: sum(r["gold_passage"] in r["retrieved"] for r in rows if r["split"] == split and r["kind"] == "answerable")
    / sum(1 for r in rows if r["split"] == split and r["kind"] == "answerable")
    for split in ("dev", "test")
}

candidates = sorted({round(r["top_dense"], 3) for r in rows if r["split"] == "dev"})
best_thr = max([0.0] + candidates, key=lambda t: summarize("dev", t)["balanced"])

test_answerable = [r for r in rows if r["split"] == "test" and r["kind"] == "answerable"]
good = [r for r in test_answerable if correct(r) and not refused(r)]
citation = sum(cited_gold(r) for r in good) / max(len(good), 1)

report = {
    "retrieval_recall@3": retrieval_hit,
    "threshold_picked_on_dev": best_thr,
    "test_prompt_only": summarize("test", 0.0),
    "test_with_threshold": summarize("test", best_thr),
    "citation_points_to_gold_passage": citation,
}
json.dump(report, open("results_rag.json", "w"), indent=2)
print(json.dumps(report, indent=2))

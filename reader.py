import json
import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from retrieve import passages

name = "deepset/roberta-base-squad2"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForQuestionAnswering.from_pretrained(name).eval()


def read(question, passage):
    enc = tok(question, passage, return_tensors="pt", truncation="only_second", max_length=384, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    with torch.no_grad():
        out = model(**enc)
    start, end = out.start_logits[0].numpy(), out.end_logits[0].numpy()
    null = float(start[0] + end[0])
    ctx = [i for i, s in enumerate(seq) if s == 1]
    best, span = -1e9, (ctx[0], ctx[0])
    for i in ctx:
        for j in range(i, min(i + 30, ctx[-1] + 1)):
            if seq[j] != 1:
                break
            score = float(start[i] + end[j])
            if score > best:
                best, span = score, (i, j)
    text = passage[offsets[span[0]][0]:offsets[span[1]][1]]
    return text, best, null


rows = [json.loads(l) for l in open("generations.jsonl")]
with open("reader_outputs.jsonl", "w") as out:
    for n, r in enumerate(rows):
        cands = [(i, *read(r["question"], passages[i])) for i in r["retrieved"]]
        i, text, best, null = max(cands, key=lambda c: c[2] - c[3])
        out.write(json.dumps({"id": r["id"], "split": r["split"], "kind": r["kind"], "answers": r["answers"],
                              "gold_passage": r["gold_passage"], "retrieved": r["retrieved"],
                              "answer": text, "answer_passage": i, "margin": best - null}) + "\n")
        if n % 50 == 0:
            print(n, flush=True)

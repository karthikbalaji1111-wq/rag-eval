import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from retrieve import data, passages, dense_scores, hybrid_scores

name = "Qwen/Qwen2.5-0.5B-Instruct"
device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
llm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()

system = "Answer the question using only the numbered passages. Keep the answer short and cite the passage like [1]. If the passages do not contain the answer, reply exactly: I don't know."


def build_prompt(question, ids):
    context = "\n\n".join(f"[{n + 1}] {passages[i]}" for n, i in enumerate(ids))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def retrieve(question, k=3):
    order = np.argsort(-hybrid_scores(question))[:k]
    top_dense = float(dense_scores(question)[order[0]])
    return [int(i) for i in order], top_dense


records = []
for split in ("dev", "test"):
    for kind in ("answerable", "unanswerable"):
        for it in data[split][kind]:
            ids, top_dense = retrieve(it["question"])
            records.append({"split": split, "kind": kind, "id": it["id"], "question": it["question"],
                            "answers": it["answers"], "gold_passage": it["passage"],
                            "retrieved": ids, "top_dense": top_dense})
print(len(records), "questions")

batch = 8
with open("generations.jsonl", "w") as out:
    for i in range(0, len(records), batch):
        chunk = records[i:i + batch]
        prompts = [build_prompt(r["question"], r["retrieved"]) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = llm.generate(**enc, max_new_tokens=40, do_sample=False)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(chunk, texts):
            r["output"] = t.strip()
            out.write(json.dumps(r) + "\n")
        out.flush()
        print(i + len(chunk), "/", len(records), flush=True)

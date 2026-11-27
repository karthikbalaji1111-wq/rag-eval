import json
import random
from datasets import load_dataset

random.seed(7)
raw = load_dataset("rajpurkar/squad_v2", split="validation")

passages = sorted(set(raw["context"]))
passage_id = {p: i for i, p in enumerate(passages)}

answerable, unanswerable = [], []
for row in raw:
    item = {
        "id": row["id"],
        "question": row["question"],
        "passage": passage_id[row["context"]],
        "answers": row["answers"]["text"],
    }
    (answerable if item["answers"] else unanswerable).append(item)

random.shuffle(answerable)
random.shuffle(unanswerable)
answerable, unanswerable = answerable[:300], unanswerable[:300]

json.dump({
    "passages": passages,
    "dev": {"answerable": answerable[:100], "unanswerable": unanswerable[:100]},
    "test": {"answerable": answerable[100:], "unanswerable": unanswerable[100:]},
}, open("data.json", "w"))
print(len(passages), "passages")
print("dev", 100, 100, "test", 200, 200)

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from bm25 import BM25

data = json.load(open("data.json"))
passages = data["passages"]
bm25 = BM25(passages)
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
passage_vecs = encoder.encode(passages, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def bm25_scores(q):
    return np.array(bm25.scores(q))


def dense_scores(q):
    return passage_vecs @ encoder.encode([q], normalize_embeddings=True)[0]


def hybrid_scores(q, k=60):
    out = np.zeros(len(passages))
    for s in (bm25_scores(q), dense_scores(q)):
        ranks = np.empty(len(s), dtype=int)
        ranks[np.argsort(-s)] = np.arange(len(s))
        out += 1.0 / (k + ranks + 1)
    return out


methods = {"bm25": bm25_scores, "dense": dense_scores, "hybrid": hybrid_scores}


def evaluate(items, scorer):
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    rr = 0.0
    for it in items:
        order = np.argsort(-scorer(it["question"]))
        rank = int(np.where(order == it["passage"])[0][0]) + 1
        rr += 1.0 / rank
        for k in hits:
            hits[k] += rank <= k
    n = len(items)
    return {**{f"recall@{k}": v / n for k, v in hits.items()}, "mrr": rr / n}


if __name__ == "__main__":
    items = data["dev"]["answerable"] + data["test"]["answerable"]
    results = {name: evaluate(items, fn) for name, fn in methods.items()}
    for name, r in results.items():
        print(name, {k: round(v, 3) for k, v in r.items()})
    json.dump({"passages": len(passages), "questions": len(items), "results": results}, open("results_retrieval.json", "w"), indent=2)

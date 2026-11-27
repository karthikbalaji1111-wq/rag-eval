# rag-eval

A small question answering pipeline over Wikipedia passages where I measure every stage instead of just eyeballing a demo. Everything runs locally on my MacBook, no API keys.

Data is SQuAD 2.0 (validation set): 1,204 unique passages as the corpus, and 600 questions I sampled from it. Half the questions have an answer in the corpus and half are the adversarial "unanswerable" kind that look very similar to a passage but aren't answered by it. 100+100 of those are a dev set for picking thresholds, 200+200 are the test set.

Pipeline: retrieve top 3 passages, hand them to a reader/generator, and decide whether to answer or say it doesn't know.

## 1. Retrieval

BM25 is written from scratch in `bm25.py`. Dense is `all-MiniLM-L6-v2`. Hybrid is reciprocal rank fusion of the two. 500 answerable questions, 1,204 passages.

| | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.797 | 0.900 | 0.927 | 0.943 | 0.853 |
| dense | 0.633 | 0.870 | 0.920 | 0.943 | 0.759 |
| hybrid | 0.770 | 0.923 | 0.937 | 0.967 | 0.851 |

I expected dense to win and it didn't. SQuAD questions are written by looking at the passage, so they share a lot of words with it, which is exactly what BM25 is good at. Hybrid wins on recall@3 and beyond, so I used it to feed the reader. The passages are short paragraphs, so this doesn't test chunking at all.

## 2. Answering with a small LLM (didn't work well)

First attempt: `Qwen2.5-0.5B-Instruct` with the top 3 passages and instructions to cite like [1] and say "I don't know" if the passages don't answer. On the 400 test questions:

- answerable questions: 55% contain the right answer
- unanswerable questions: it said "I don't know" only 5% of the time, so it made something up 95% of the time
- it cited a passage in only 29 of 400 answers, and sometimes the whole output was just "[2]"

Using the retrieval score as a refusal threshold didn't rescue it. The median top-1 similarity is 0.57 for answerable and 0.52 for unanswerable questions, so they overlap too much. The best dev threshold refused 73% of answerable questions to catch 85% of unanswerable ones, which is not usable. A 0.5B model just doesn't follow this kind of instruction reliably.

## 3. Extractive reader with abstention

Second attempt: `deepset/roberta-base-squad2`, which picks an answer span from each of the 3 passages and also scores "no answer". I take the passage with the best span-minus-null margin and refuse if the margin is below a threshold.

| test set (200 + 200) | answerable correct | wrongly refused | unanswerable refused | made something up |
|---|---|---|---|---|
| never refuse | 85.0% | 0% | 0% | 100% |
| refuse when margin < 0 | 80.5% | 10.5% | 78.0% | 22.0% |
| margin < 2 | 77.0% | 15.5% | 85.5% | 14.5% |
| margin < 4 | 70.0% | 24.5% | 91.0% | 9.0% |

You can slide the threshold depending on how bad a wrong answer is compared with a refusal. When the reader does answer correctly, the answer came from the gold passage 99.4% of the time, so the "which passage did this come from" citation is reliable.

The threshold chosen on the dev set was -1.0, which did slightly worse on test than just using 0 (balanced score 0.760 vs 0.793). With 100 dev questions per kind that's not surprising, and I left the numbers as they came out.

## Caveats

- The reader was trained on SQuAD 2.0's train split, so it's well matched to this data. Real documents would be harder. This pipeline mostly shows how to measure the stages, not that the numbers transfer.
- "Correct" means the normalized gold answer matches or is contained in the prediction. That's lenient on span boundaries.
- Sample sizes are small (200 per kind), so a couple of points either way is noise.

## Running it

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers datasets sentence-transformers numpy
.venv/bin/python corpus.py
.venv/bin/python retrieve.py
.venv/bin/python rag.py
.venv/bin/python eval_rag.py
.venv/bin/python reader.py
.venv/bin/python eval_reader.py
```

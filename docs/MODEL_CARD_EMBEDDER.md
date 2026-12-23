---
license: mit
base_model: BAAI/bge-base-en-v1.5
library_name: sentence-transformers
pipeline_tag: sentence-similarity
language: en
tags:
  - biomedical
  - retrieval
  - pubmed
---

# medrag-bge-base-pubmed (hn5-n20k-t02)

A fine-tune of [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) for finding 2025 PubMed
abstracts from research questions. It was trained and evaluated as part of
[MedRAG](https://github.com/abhijeetmishra2104/medrag). **It did not beat its base model on any held-out
test, so MedRAG does not use it.** It is published as the record of the experiment.

## Training

- **Data.** 19,097 synthetic (question, abstract chunk) pairs from 2025 PubMed abstracts, each with 5 hard
  negatives mined by hybrid search and screened by a cross-encoder (MedCPT). Every paper used in the
  project's evaluation was removed first. Details: `docs/TRAINING_DATA_CARD.md` in the repository.
- **Loss.** Cached multiple-negatives ranking loss: the other passages in the batch and the 5 hard negatives
  are the wrong answers for each question. Batch 64, mini-batch 32, temperature 0.02 (scale 50).
- **Settings.** 1 epoch planned (298 steps), learning rate 2e-5, 10% warm-up, weight decay 0.01, max length
  512, seed 42. Query prefix unchanged: `Represent this sentence for searching relevant passages: `.
- **Checkpoint.** Step 118 of 236 run, chosen by nDCG@10 on the project's golden *dev* questions, so dev
  scores are optimistic.
- **Hardware.** One Kaggle T4, 3,844 s of training, peak memory 8.19 GB. Cost 0.

## Evaluation (paired against the base model; 95% interval, permutation p)

| Test | Base | This model | Difference |
|---|---|---|---|
| Golden test questions (108), candidate pool, nDCG@10 | 0.8774 | 0.8727 | −0.0046 [−0.0200, +0.0102], p 0.548 |
| Golden test, full corpus, dense, nDCG@10 | 0.866 | 0.871 | +0.006 [−0.010, +0.021], p 0.487 |
| Golden test, full corpus, hybrid + MedCPT rerank, nDCG@10 | 0.880 | 0.887 | +0.007 [−0.002, +0.018], p 0.143 |
| Same, every top-20 paper judged (final_v2, 9,944 labels) | 0.859 | 0.865 | +0.006 [−0.002, +0.016], p 0.166 |
| SciFact, dense, nDCG@10 | 0.7417 | 0.7440 | +0.0022, p 0.809 |
| NFCorpus, dense, nDCG@10 | 0.3742 | 0.3833 | +0.0090, p 0.137 |
| TREC-COVID, dense, nDCG@10 | 0.7818 | 0.7375 | −0.0443 [−0.0765, −0.0148], p 0.005 |

All numbers and the commands that produced them: `docs/RESULTS.md`, section "Fine-tuned embedder".

## Limitations

- No significant gain on held-out questions; a significant loss on TREC-COVID (COVID-19 literature), a sign
  of forgetting outside the training distribution.
- Trained on synthetic questions written by a small language model; they are easier and more uniform than
  real questions (validation nDCG@10 rose to 0.989 while real-question scores did not move).
- 22 of the 29 relevant papers it newly brought into test top-10 lists had been used as *negatives* during
  training (for other questions): hard-negative mining cannot tell "wrong for this question" from "never
  relevant", so some negatives teach the model to push away papers that matter elsewhere.
- English, 2025 PubMed abstracts only. Not a medical device; not for clinical decisions.

## Licence

MIT for the weights of this fine-tune. The base model is MIT. Abstracts used for training belong to their
publishers and are not redistributed here.

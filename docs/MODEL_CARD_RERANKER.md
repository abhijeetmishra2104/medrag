---
license: mit
base_model: cross-encoder/ms-marco-MiniLM-L12-v2
library_name: sentence-transformers
pipeline_tag: text-ranking
language: en
tags:
  - biomedical
  - reranking
  - cross-encoder
  - distillation
  - pubmed
---

# medrag-minilm-l12-pubmed-reranker (l12-mse)

A cross-encoder that scores how well a 2025 PubMed abstract passage answers a research question. It is
[cross-encoder/ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) trained to
copy the scores of [ncbi/MedCPT-Cross-Encoder](https://huggingface.co/ncbi/MedCPT-Cross-Encoder) (knowledge
distillation), as part of [MedRAG](https://github.com/abhijeetmishra2104/medrag). **It stays below its
teacher on held-out questions, so MedRAG keeps MedCPT.** It is published as the record of the experiment.

## Training

- **Data.** 64,554 synthetic questions about 2025 PubMed abstracts, each with its positive passage and 7 hard
  negatives from the hybrid (dense + BM25) search the system uses, screened for false negatives. Every paper
  used in the project's evaluation was removed first. Details: `docs/TRAINING_DATA_CARD.md` in the repository.
- **Target.** MedCPT-Cross-Encoder's score for every (question, passage) pair: 500,483 pairs.
- **Loss.** Mean squared error between the student's score and the teacher's (pointwise distillation).
- **Settings.** 1 epoch (7,820 steps), batch 64, learning rate 2e-5, 10% warm-up, weight decay 0.01, max length
  512, seed 42. Checkpoint at step 5,865, chosen on synthetic validation queries.
- **Hardware.** One Kaggle T4, 6,201 s of training, peak memory 7.06 GB. Cost 0.

## Evaluation

Re-ranking the top 30 passages of the hybrid first stage; nDCG@10 at the paper level against the project's
relevance labels. Paired differences with the 95% bootstrap interval and permutation p.

| Questions | No reranking | MedCPT (teacher) | Untrained MiniLM-L12 | This model | This model vs MedCPT |
|---|---|---|---|---|---|
| Golden dev (70) | 0.8348 | 0.8460 | 0.7980 | 0.8179 | −0.0280 [−0.0476, −0.0100], p 0.005 |
| Golden test (108), full corpus | 0.870 | 0.880 | not run | 0.866 | −0.014 [−0.028, −0.001], p 0.036 |
| Golden test (108), every top-20 paper judged | 0.850 | 0.859 | not run | 0.845 | −0.014 [−0.027, −0.001], p 0.038 |

All numbers and the commands that produced them: `docs/RESULTS.md`, sections "Fine-tuned reranker" and
"Ablation summary" (final_v1; final_v2 for the row with every top-20 paper judged).

## Limitations

- Below its teacher on both golden splits, and no better than skipping reranking (dev −0.017, p 0.119; test
  0.866 against 0.870). Distillation from 64k synthetic questions recovered part of the gap from the
  web-search starting point (+0.020 on dev against the untrained model, p 0.059), not all of it.
- Synthetic training questions come from one small language model; they are more uniform than real ones.
- English, 2025 PubMed abstracts only. Not a medical device; not for clinical decisions.

## Licence

MIT for the weights of this fine-tune. The base model is Apache 2.0. The teacher, MedCPT, is listed on the Hub
with licence "other" and an NCBI/NLM research disclaimer; this model learned from its scores, so read its terms
before reusing this model. Abstracts used for training belong to their publishers and are not redistributed here.

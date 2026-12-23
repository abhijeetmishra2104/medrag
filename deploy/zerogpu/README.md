---
title: MedRAG
emoji: 📚
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Research answers from 2025 PubMed abstracts, with citations
---

# MedRAG demo

Answers research questions from 2025 PubMed abstracts, with every claim cited. Research summary only, not
medical advice.

Source code, evaluation and limits: https://github.com/abhijeetmishra2104/medrag

How this free Space runs: the search index (299,573 passages) is held in memory and searched on the CPU; the
medical reranker (MedCPT) runs on a GPU lent for each question (ZeroGPU). Answers are written by free
language-model tiers, with a daily cap; after the cap the demo still lists the most relevant papers. The Space
sleeps when nobody uses it; the first visit after a pause waits while it loads.

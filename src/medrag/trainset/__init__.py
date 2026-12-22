"""Training data for fine-tuning the embedder and the reranker.

Pipeline: hold out every evaluation paper and question (``leakage``), sample passages that cover the corpus
(``sample``), write synthetic queries with an open model on a free GPU (``generate``), filter them
(``quality``), mine hard negatives (``negatives``), split by document (``split``).
"""

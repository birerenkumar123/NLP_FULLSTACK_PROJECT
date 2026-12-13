"""Extractive summarisation with TextRank (graph-based PageRank over sentence similarity)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .engine import get_nlp


def summarize(text: str, n_sentences: int = 3) -> dict:
    doc = get_nlp()(text)
    sents = [s.text.strip() for s in doc.sents if s.text.strip()]
    if len(sents) <= n_sentences:
        return {"summary": " ".join(sents), "selected": []}

    try:
        X = TfidfVectorizer(stop_words="english").fit_transform(sents)
    except ValueError:
        return {"summary": " ".join(sents[:n_sentences]), "selected": []}

    sim = (X @ X.T).toarray()          # cosine similarity (rows are L2-normalised)
    np.fill_diagonal(sim, 0)
    out_deg = sim.sum(axis=1, keepdims=True)
    out_deg[out_deg == 0] = 1
    M = sim / out_deg                  # row-stochastic transition matrix

    n, d = len(sents), 0.85
    scores = np.full(n, 1.0 / n)
    for _ in range(50):                # PageRank power iteration
        scores = (1 - d) / n + d * (M.T @ scores)

    top = sorted(np.argsort(scores)[::-1][:n_sentences])
    return {
        "summary": " ".join(sents[i] for i in top),
        "selected": [{"index": int(i), "score": round(float(scores[i]), 4),
                      "sentence": sents[i]} for i in top],
    }

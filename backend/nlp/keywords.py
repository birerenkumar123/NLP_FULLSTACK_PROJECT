"""Keyword extraction: noun-phrase chunking + TF-IDF weighting + named-entity boost."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .engine import get_nlp


def extract_keywords(text: str, top_k: int = 10) -> list[dict]:
    doc = get_nlp()(text)

    candidates = Counter()
    for chunk in doc.noun_chunks:
        phrase = " ".join(t.lemma_.lower() for t in chunk
                          if t.is_alpha and not t.is_stop)
        if phrase:
            candidates[phrase] += 1

    tfidf = {}
    sents = [s.text for s in doc.sents]
    if len(sents) >= 2:
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            X = vec.fit_transform(sents)
            weights = np.asarray(X.sum(axis=0)).ravel()
            tfidf = dict(zip(vec.get_feature_names_out(), weights))
        except ValueError:
            pass

    entities = {e.text.lower() for e in doc.ents}
    scored = {p: freq + tfidf.get(p, 0.0) + (1.0 if p in entities else 0.0)
              for p, freq in candidates.items()}
    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [{"keyword": k, "score": round(float(v), 3)} for k, v in ranked]

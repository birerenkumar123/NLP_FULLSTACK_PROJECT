"""Supervised text classification: TF-IDF features + logistic regression."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .datasets import load_labeled


class TextClassifier:
    def __init__(self, dataset: str):
        texts, labels = load_labeled(dataset)
        self.pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000),
        )
        self.pipeline.fit(texts, labels)
        self.labels = [str(l) for l in self.pipeline.classes_]

    def predict(self, text: str) -> dict:
        probs = self.pipeline.predict_proba([text])[0]
        best = int(probs.argmax())
        return {
            "label": self.labels[best],
            "confidence": round(float(probs[best]), 3),
            "probabilities": {l: round(float(p), 3) for l, p in zip(self.labels, probs)},
        }

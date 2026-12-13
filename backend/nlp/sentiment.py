"""Sentiment analysis combining a trained ML model and a rule-based lexicon with negation."""
import re

from .classifier import TextClassifier

POSITIVE = {"good", "great", "excellent", "love", "happy", "amazing", "fantastic",
            "wonderful", "best", "nice", "enjoy", "pleased", "awesome", "delicious"}
NEGATIVE = {"bad", "terrible", "awful", "hate", "sad", "worst", "poor", "horrible",
            "disappointing", "angry", "broken", "failed", "boring", "slow", "cold"}
NEGATORS = {"not", "no", "never", "none", "hardly", "nothing"}


def lexicon_score(text: str) -> tuple[int, list[str]]:
    tokens = re.findall(r"[a-z']+", text.lower())
    score, hits = 0, []
    for i, tok in enumerate(tokens):
        polarity = 1 if tok in POSITIVE else -1 if tok in NEGATIVE else 0
        if polarity == 0:
            continue
        window = tokens[max(0, i - 2):i]          # look 2 words back for negation
        if any(w in NEGATORS or w.endswith("n't") for w in window):
            polarity = -polarity
        score += polarity
        hits.append(tok)
    return score, hits


class SentimentAnalyzer:
    def __init__(self):
        self.model = TextClassifier("sentiment.csv")

    def predict(self, text: str) -> dict:
        score, hits = lexicon_score(text)
        lex_label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
        return {
            "model": self.model.predict(text),
            "lexicon": {"score": score, "label": lex_label, "hits": hits},
        }

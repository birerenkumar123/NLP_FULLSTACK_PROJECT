"""Shared spaCy pipeline (loaded once, reused by every NLP module)."""
import spacy
from spacy.lang.en.stop_words import STOP_WORDS as _SPACY_STOPWORDS

STOP_WORDS = set(_SPACY_STOPWORDS)
_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

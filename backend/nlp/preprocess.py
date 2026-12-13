"""Text cleaning, tokenisation, sentence segmentation, stopwords, lemmatisation, stemming."""
import re

from nltk.stem import PorterStemmer

from .engine import STOP_WORDS, get_nlp

_stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text)   # remove URLs
    text = re.sub(r"<[^>]+>", " ", text)        # strip HTML tags
    text = re.sub(r"\s+", " ", text)            # normalise whitespace
    return text.strip()


def preprocess(text: str, stem: bool = True) -> dict:
    cleaned = clean_text(text)
    doc = get_nlp()(cleaned)

    processed = []  # lowercased, stopwords & punctuation removed, lemmatised
    for tok in doc:
        if tok.is_space or tok.is_punct or tok.lower_ in STOP_WORDS:
            continue
        processed.append(tok.lemma_.lower())

    return {
        "cleaned_text": cleaned,
        "sentences": [s.text.strip() for s in doc.sents],
        "tokens": [t.text for t in doc if not t.is_space],
        "processed_tokens": processed,
        "stemmed_tokens": [_stemmer.stem(w) for w in processed] if stem else [],
    }


def preprocess_tokens(text: str) -> list[str]:
    return preprocess(text, stem=False)["processed_tokens"]

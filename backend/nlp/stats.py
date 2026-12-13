"""Corpus statistics: counts, readability (Flesch), lexical diversity, n-gram frequencies."""
import re
from collections import Counter

from .engine import STOP_WORDS, get_nlp


def _syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word.lower())
    n = len(groups)
    if word.lower().endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def text_statistics(text: str) -> dict:
    doc = get_nlp()(text)
    words = [t.text for t in doc if t.is_alpha]
    sentences = list(doc.sents)
    n_words, n_sents = len(words), max(1, len(sentences))
    syllables = sum(_syllables(w) for w in words) or 1

    flesch = 206.835 - 1.015 * (n_words / n_sents) - 84.6 * (syllables / max(1, n_words))
    content = [t.lemma_.lower() for t in doc if t.is_alpha and t.lower_ not in STOP_WORDS]
    bigrams = Counter(zip(content, content[1:]))

    return {
        "characters": len(text),
        "words": n_words,
        "sentences": len(sentences),
        "avg_sentence_length": round(n_words / n_sents, 2),
        "avg_word_length": round(sum(len(w) for w in words) / max(1, n_words), 2),
        "syllables": syllables,
        "flesch_reading_ease": round(flesch, 2),
        "lexical_diversity": round(len({w.lower() for w in words}) / max(1, n_words), 3),
        "top_words": [[w, c] for w, c in Counter(content).most_common(10)],
        "top_bigrams": [[f"{a} {b}", c] for (a, b), c in bigrams.most_common(5)],
    }

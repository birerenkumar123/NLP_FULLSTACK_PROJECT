"""Text similarity: TF-IDF cosine, lemma-level Jaccard overlap, and character-level ratio."""
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import preprocess_tokens


def text_similarity(a: str, b: str) -> dict:
    try:
        vecs = TfidfVectorizer().fit([a, b]).transform([a, b])
        cosine = float(cosine_similarity(vecs[0], vecs[1])[0][0])
    except ValueError:  # no usable vocabulary (e.g. only stopwords)
        cosine = 0.0

    ta, tb = set(preprocess_tokens(a)), set(preprocess_tokens(b))
    jaccard = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    char_ratio = SequenceMatcher(None, a.lower(), b.lower()).ratio()

    return {
        "tfidf_cosine": round(cosine, 4),
        "lemma_jaccard": round(jaccard, 4),
        "character_ratio": round(char_ratio, 4),
        "shared_terms": sorted(ta & tb)[:25],
    }

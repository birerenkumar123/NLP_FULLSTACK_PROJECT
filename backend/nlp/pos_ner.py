"""Part-of-speech tagging, dependency parsing, and named entity recognition."""
import spacy

from .engine import get_nlp


def pos_tags(text: str) -> list[dict]:
    doc = get_nlp()(text)
    return [
        {"text": t.text, "lemma": t.lemma_, "pos": t.pos_, "tag": t.tag_,
         "dependency": t.dep_, "head": t.head.text}
        for t in doc if not t.is_space
    ]


def named_entities(text: str) -> list[dict]:
    doc = get_nlp()(text)
    return [
        {"text": e.text, "label": e.label_, "meaning": spacy.explain(e.label_)}
        for e in doc.ents
    ]

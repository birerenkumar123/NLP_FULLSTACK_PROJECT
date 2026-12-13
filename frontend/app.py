"""Streamlit frontend. Talks to the FastAPI backend over HTTP.
Run:  streamlit run frontend/app.py
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="NLP Studio", page_icon="🧠", layout="wide")
st.title("🧠 NLP Studio")
st.caption("Streamlit → FastAPI → spaCy · scikit-learn · NLTK")

TASKS = {
    "Full analysis": "analyze",
    "Preprocessing": "preprocess",
    "POS & NER": "pos-ner",
    "Sentiment": "sentiment",
    "Classification": "classify",
    "Keywords": "keywords",
    "Summarization": "summarize",
    "Topic modeling": "topics",
    "Text similarity": "similarity",
    "Text statistics": "stats",
}

SAMPLE = ("Apple announced a new iPhone in Cupertino on Tuesday. Analysts said the "
          "company's stock rose after strong earnings. The product is expected to be a "
          "great success for the team in California, although some critics called the "
          "price high.")
TOPIC_SAMPLE = """The team won the championship after a thrilling final match.
The coach praised the players and the fans celebrated in the stadium.

The central bank raised interest rates and markets reacted with caution.
Investors worried about inflation and bond yields this quarter.

New software lets developers build AI models and deploy them to the cloud.
The platform adds security updates and faster processing for engineers."""


def call_api(endpoint: str, payload: dict) -> dict:
    try:
        r = requests.post(f"{API_URL}/api/{endpoint}", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError as exc:
        st.error(
            f"Cannot connect to the backend at {API_URL}. Start it in a separate "
            "terminal from the project root with "
            "`python -m uvicorn backend.main:app --reload --port 8000`, "
            "then retry. If it is running elsewhere, set API_URL to that address. "
            f"Details: {exc}"
        )
        st.stop()
    except requests.RequestException as exc:
        st.error(f"Backend error: {exc}")
        st.stop()


def table(rows: list[dict]):
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


with st.sidebar:
    st.header("NLP techniques")
    task = st.radio("Choose a task", list(TASKS))
    st.divider()
    st.caption(f"Backend: {API_URL}")

if task == "Topic modeling":
    raw_docs = st.text_area("Documents (separate with a blank line)", TOPIC_SAMPLE, height=260)
elif task == "Text similarity":
    c1, c2 = st.columns(2)
    text_a = c1.text_area("Text A", "I love playing football on weekends.", height=150)
    text_b = c2.text_area("Text B", "Football is my favourite way to relax.", height=150)
else:
    text = st.text_area("Input text", SAMPLE, height=160)

if task == "Summarization":
    n_sent = st.slider("Sentences in summary", 1, 6, 2)
if task == "Topic modeling":
    n_topics = st.slider("Number of topics", 1, 5, 2)

if not st.button("▶ Run", type="primary"):
    st.stop()

endpoint = TASKS[task]

if task == "Full analysis":
    r = call_api(endpoint, {"text": text})
    s = r["stats"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", s["words"])
    c2.metric("Sentences", s["sentences"])
    c3.metric("Flesch ease", s["flesch_reading_ease"])
    c4.metric("Sentiment", r["sentiment"]["model"]["label"])
    st.subheader("Classification")
    st.write(f"**{r['classification']['label']}** ({r['classification']['confidence']:.0%} confidence)")
    st.subheader("Summary")
    st.write(r["summary"]["summary"])
    st.subheader("Keywords")
    table(r["keywords"])
    st.subheader("Named entities")
    table(r["entities"])
    st.subheader("Top words")
    st.bar_chart(pd.DataFrame(s["top_words"], columns=["word", "count"]).set_index("word"))

elif task == "Preprocessing":
    r = call_api(endpoint, {"text": text})
    st.subheader("Sentences")
    st.write(r["sentences"])
    st.subheader("Raw tokens")
    st.write(r["tokens"])
    st.subheader("Lemmatised, stopwords removed")
    st.write(r["processed_tokens"])
    st.subheader("Stemmed (Porter)")
    st.write(r["stemmed_tokens"])

elif task == "POS & NER":
    r = call_api(endpoint, {"text": text})
    st.subheader("Part-of-speech tags and dependencies")
    table(r["pos"])
    st.subheader("Named entities")
    table(r["entities"])

elif task == "Sentiment":
    r = call_api(endpoint, {"text": text})
    m, lex = r["model"], r["lexicon"]
    c1, c2 = st.columns(2)
    c1.metric("ML prediction", m["label"], f"{m['confidence']:.0%} confidence")
    c2.metric("Lexicon prediction", lex["label"], f"score {lex['score']}")
    st.bar_chart(pd.Series(m["probabilities"], name="probability"))
    st.write("Lexicon hits:", lex["hits"] or "none")

elif task == "Classification":
    r = call_api(endpoint, {"text": text})
    st.metric("Predicted category", r["label"], f"{r['confidence']:.0%} confidence")
    st.bar_chart(pd.Series(r["probabilities"], name="probability"))

elif task == "Keywords":
    r = call_api(endpoint, {"text": text, "top_k": 10})
    table(r)

elif task == "Summarization":
    r = call_api(endpoint, {"text": text, "n_sentences": n_sent})
    st.subheader("Summary")
    st.write(r["summary"])
    if r["selected"]:
        st.subheader("Selected sentences (TextRank score)")
        table(r["selected"])

elif task == "Topic modeling":
    docs = [d.strip() for d in raw_docs.split("\n\n") if d.strip()]
    r = call_api(endpoint, {"texts": docs, "n_topics": n_topics, "n_words": 6})
    st.subheader("Discovered topics")
    for t in r["topics"]:
        st.write(f"**Topic {t['topic']}:** " + ", ".join(t["words"]))
    st.subheader("Document assignments")
    table(r["documents"])

elif task == "Text similarity":
    r = call_api(endpoint, {"text_a": text_a, "text_b": text_b})
    c1, c2, c3 = st.columns(3)
    c1.metric("TF-IDF cosine", r["tfidf_cosine"])
    c2.metric("Lemma Jaccard", r["lemma_jaccard"])
    c3.metric("Character ratio", r["character_ratio"])
    st.write("Shared terms:", r["shared_terms"] or "none")

elif task == "Text statistics":
    r = call_api(endpoint, {"text": text})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", r["words"])
    c2.metric("Sentences", r["sentences"])
    c3.metric("Flesch reading ease", r["flesch_reading_ease"])
    c4.metric("Lexical diversity", r["lexical_diversity"])
    st.subheader("Top bigrams")
    table([{"bigram": b, "count": c} for b, c in r["top_bigrams"]])
    st.subheader("Top words")
    st.bar_chart(pd.DataFrame(r["top_words"], columns=["word", "count"]).set_index("word"))

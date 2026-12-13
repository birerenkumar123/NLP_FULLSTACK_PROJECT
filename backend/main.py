"""FastAPI backend exposing every NLP technique as a REST endpoint.
Run from the project root:  uvicorn backend.main:app --reload
"""
from fastapi import FastAPI, Request

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .nlp.classifier import TextClassifier
from .nlp.keywords import extract_keywords
from .nlp.pos_ner import named_entities, pos_tags
from .nlp.preprocess import preprocess
from .nlp.sentiment import SentimentAnalyzer
from .nlp.similarity import text_similarity
from .nlp.stats import text_statistics
from .nlp.summarizer import summarize
from .nlp.topics import topic_model
from .schemas import KeywordsIn, SimilarityIn, SummarizeIn, TextIn, TopicsIn

app = FastAPI(title="NLP Full-Stack API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Models are trained once at startup from the CSVs in backend/data
sentiment_analyzer = SentimentAnalyzer()
topic_classifier = TextClassifier("news.csv")


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/preprocess")
def api_preprocess(body: TextIn):
    return preprocess(body.text, stem=True)


@app.post("/api/pos-ner")
def api_pos_ner(body: TextIn):
    return {"pos": pos_tags(body.text), "entities": named_entities(body.text)}


@app.post("/api/sentiment")
def api_sentiment(body: TextIn):
    return sentiment_analyzer.predict(body.text)


@app.post("/api/classify")
def api_classify(body: TextIn):
    return topic_classifier.predict(body.text)


@app.post("/api/keywords")
def api_keywords(body: KeywordsIn):
    return extract_keywords(body.text, body.top_k)


@app.post("/api/summarize")
def api_summarize(body: SummarizeIn):
    return summarize(body.text, body.n_sentences)


@app.post("/api/topics")
def api_topics(body: TopicsIn):
    return topic_model(body.texts, body.n_topics, body.n_words)


@app.post("/api/similarity")
def api_similarity(body: SimilarityIn):
    return text_similarity(body.text_a, body.text_b)


@app.post("/api/stats")
def api_stats(body: TextIn):
    return text_statistics(body.text)


@app.post("/api/analyze")
def api_analyze(body: TextIn):
    """Runs the full pipeline in one call."""
    text = body.text
    return {
        "stats": text_statistics(text),
        "preprocessing": preprocess(text, stem=True),
        "entities": named_entities(text),
        "sentiment": sentiment_analyzer.predict(text),
        "classification": topic_classifier.predict(text),
        "keywords": extract_keywords(text),
        "summary": summarize(text, 2),
    }

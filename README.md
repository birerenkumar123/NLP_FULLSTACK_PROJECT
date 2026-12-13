# NLP Full-Stack Project

A complete NLP application: a **FastAPI** backend that serves NLP techniques
as REST endpoints, and a simple **Streamlit** frontend that calls them.

```
nlp-fullstack/
├── requirements.txt
├── README.md
├── backend/
│   ├── main.py            # FastAPI app and all /api routes
│   ├── schemas.py         # Pydantic request models
│   ├── data/              # Bundled training data (CSV)
│   └── nlp/
│       ├── engine.py      # spaCy pipeline loader (shared)
│       ├── datasets.py    # CSV loader
│       ├── preprocess.py  # Cleaning, tokenisation, stopwords, lemma, stem
│       ├── pos_ner.py     # POS tagging, dependency parsing, NER
│       ├── classifier.py  # TF-IDF + logistic regression classifier
│       ├── sentiment.py   # ML sentiment + lexicon with negation handling
│       ├── keywords.py    # Noun-phrase keywords + TF-IDF + entity boost
│       ├── summarizer.py  # Extractive TextRank summarisation
│       ├── topics.py      # LDA topic modelling
│       ├── similarity.py  # TF-IDF cosine, Jaccard, edit-based similarity
│       └── stats.py       # Readability, lexical diversity, n-grams
└── frontend/
    └── app.py             # Streamlit UI
```

## NLP techniques implemented

| Area | Technique | Where |
|---|---|---|
| Text cleaning | URL/HTML removal, whitespace normalisation | `preprocess.py` |
| Tokenisation | Word tokenisation, sentence segmentation | `preprocess.py` |
| Normalisation | Lowercasing, punctuation and stopword removal | `preprocess.py` |
| Morphology | Lemmatisation (spaCy), stemming (Porter) | `preprocess.py` |
| Syntax | POS tagging, dependency parsing | `pos_ner.py` |
| Information extraction | Named entity recognition | `pos_ner.py` |
| Representation | Bag-of-words, TF-IDF, n-grams | `keywords.py`, `similarity.py`, `stats.py` |
| Classification | TF-IDF + logistic regression (supervised) | `classifier.py` |
| Sentiment | Trained ML model + lexicon with negation scope | `sentiment.py` |
| Keyword extraction | Noun-chunk candidates, TF-IDF scoring, NER boost | `keywords.py` |
| Summarisation | Extractive TextRank (PageRank on similarity graph) | `summarizer.py` |
| Topic modelling | Latent Dirichlet Allocation (unsupervised) | `topics.py` |
| Similarity | TF-IDF cosine, lemma Jaccard, character ratio | `similarity.py` |
| Statistics | Flesch reading ease, lexical diversity, word/sentence metrics | `stats.py` |

## Setup

Requires Python 3.10+.

```bash
cd nlp-fullstack
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Terminal 1 (backend):
```bash
uvicorn backend.main:app --reload --port 8000
```
API docs are at http://localhost:8000/docs

Terminal 2 (frontend):
```bash
streamlit run frontend/app.py
```
Open http://localhost:8501

If the frontend reports that it cannot connect to `localhost:8000`, start the
backend in Terminal 1 and leave it running. The backend must be running before
you click **Run** in the frontend.

If the backend runs elsewhere, set `API_URL`, for example
`API_URL=http://myserver:8000 streamlit run frontend/app.py`.

## API endpoints

| Method | Endpoint | Body |
|---|---|---|
| POST | `/api/analyze` | `{"text": "..."}` (runs everything) |
| POST | `/api/preprocess` | `{"text": "..."}` |
| POST | `/api/pos-ner` | `{"text": "..."}` |
| POST | `/api/sentiment` | `{"text": "..."}` |
| POST | `/api/classify` | `{"text": "..."}` |
| POST | `/api/keywords` | `{"text": "...", "top_k": 10}` |
| POST | `/api/summarize` | `{"text": "...", "n_sentences": 3}` |
| POST | `/api/topics` | `{"texts": ["...", "..."], "n_topics": 2}` |
| POST | `/api/similarity` | `{"text_a": "...", "text_b": "..."}` |
| POST | `/api/stats` | `{"text": "..."}` |

## Extending
- **New technique:** add a module in `backend/nlp/`, expose it with a route in `main.py`, and add a page branch in `frontend/app.py`.
- **Better models:** replace the bundled CSVs in `backend/data/` with your own labelled data, or swap `en_core_web_sm` for `en_core_web_md` or `en_core_web_trf` for better accuracy.

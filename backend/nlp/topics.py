"""Unsupervised topic modelling with Latent Dirichlet Allocation."""
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def topic_model(texts: list[str], n_topics: int = 2, n_words: int = 5) -> dict:
    if len(texts) < 2:
        raise ValueError("Provide at least 2 documents for topic modelling.")

    vec = CountVectorizer(stop_words="english", max_df=0.95)
    X = vec.fit_transform(texts)
    k = min(n_topics, X.shape[0])
    lda = LatentDirichletAllocation(n_components=k, random_state=42, max_iter=20)
    doc_topics = lda.fit_transform(X)

    vocab = vec.get_feature_names_out()
    topics = [
        {"topic": i, "words": [vocab[j] for j in comp.argsort()[::-1][:n_words]]}
        for i, comp in enumerate(lda.components_)
    ]
    documents = [
        {"doc": i, "dominant_topic": int(row.argmax()),
         "distribution": [round(float(x), 3) for x in row]}
        for i, row in enumerate(doc_topics)
    ]
    return {"topics": topics, "documents": documents}

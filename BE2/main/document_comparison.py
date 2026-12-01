import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from utils import extract_texts, load_corpus, load_qrels, load_queries

np.random.seed(42)
TOP_K = 5
# TODO : at the end, python CLI file with best model for each

print("Loading dataset...")
corpus = load_corpus("corpus.jsonl")
queries = load_queries("queries.jsonl")
qrels_valid = load_qrels("valid.tsv")


print(f"Loaded {len(corpus)} documents in corpus")
print(f"Loaded {len(queries)} queries")
print(f"Loaded relevance for {len(qrels_valid)} queries (dataset)")

query_ids = list(queries.keys())
query_texts = extract_texts(queries, keys=("text",))

corpus_keys = {
    "title only": ("title",),
    "resume only": ("text",),
    "title + resume": ("title", "text"),
}
for corpus_key_name, corpus_key in corpus_keys.items():
    doc_ids = list(corpus.keys())
    doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    corpus_texts = extract_texts(corpus, keys=corpus_key)

    vectorizers = {
        "basic": CountVectorizer(),
        "stop_words": CountVectorizer(stop_words="english"),
        "tf-idf": TfidfVectorizer(stop_words="english"),
    }
    for vectorizer_name, vectorizer in vectorizers.items():
        X_corpus = vectorizer.fit_transform(corpus_texts)
        X_queries = vectorizer.transform(query_texts)

        metrics = {"accuracy": [], "precision": [], "recall": [], "f1": [], "auc": []}

        for q_idx, query_id in enumerate(query_ids):
            if query_id not in qrels_valid:
                continue

            truth_map = qrels_valid[query_id]
            sub_doc_ids = [doc_id for doc_id in truth_map]

            sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
            X_corpus_sub = X_corpus[sub_indices]

            sim_per_query = cosine_similarity(X_queries[q_idx], X_corpus_sub)
            scores = sim_per_query[0]

            ranked_sub_indices = np.argsort(scores)[::-1]
            top_k_doc_ids = {sub_doc_ids[i] for i in ranked_sub_indices[:TOP_K]}

            y_true = np.array([truth_map[d_id] for d_id in sub_doc_ids])
            y_pred = np.array(
                [1 if d_id in top_k_doc_ids else 0 for d_id in sub_doc_ids]
            )
            y_scores = scores

            metrics["accuracy"].append(accuracy_score(y_true, y_pred))
            metrics["precision"].append(
                precision_score(y_true, y_pred, zero_division=0)
            )
            metrics["recall"].append(recall_score(y_true, y_pred, zero_division=0))
            metrics["f1"].append(f1_score(y_true, y_pred, zero_division=0))
            metrics["auc"].append(roc_auc_score(y_true, y_scores))

        print(f"=== {corpus_key_name}, {vectorizer_name} ===")
        for name, vals in metrics.items():
            mean_val = np.mean(vals) if vals else float("nan")
            print(f"{name:10s}: {mean_val:.4f}")

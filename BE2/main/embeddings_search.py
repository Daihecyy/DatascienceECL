import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from utils import (
    extract_texts,
    get_sentence_transformer_model,
    load_corpus,
    load_qrels,
    load_queries,
    write_embeddings,
)

np.random.seed(42)
TOP_K = 5
print("Creating pickle file if necessary...")
write_embeddings()
df = pd.read_pickle("embeddings_minilm.pkl")

print("Loading dataset...")
corpus = load_corpus("corpus.jsonl")
queries = load_queries("queries.jsonl")
qrels_valid = load_qrels("valid.tsv")


print(f"Loaded {len(corpus)} documents in corpus")
print(f"Loaded {len(queries)} queries")
print(f"Loaded relevance for {len(qrels_valid)} queries (dataset)")

doc_ids = list(corpus.keys())
doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
query_ids = list(queries.keys())
query_texts = extract_texts(queries, keys=("text",))

metrics = {"accuracy": [], "precision": [], "recall": [], "f1": [], "auc": []}

for q_idx, query_id in enumerate(query_ids):
    if query_id not in qrels_valid:
        continue

    truth_map = qrels_valid[query_id]
    sub_doc_ids = [doc_id for doc_id in truth_map]

    sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
    X_corpus_sub = df["embeddings_corpus"][sub_indices]
    X_queries_sub = df["embeddings_queries"][q_idx]

    model = get_sentence_transformer_model()
    scores = model.similarity(X_corpus_sub, X_queries_sub)
    ranked_sub_indices = np.argsort(-scores)[:TOP_K]
    top_k_doc_ids = {sub_doc_ids[i] for i in ranked_sub_indices}

    y_true = np.array([truth_map[d_id] for d_id in sub_doc_ids])
    y_pred = np.array([1 if d_id in top_k_doc_ids else 0 for d_id in sub_doc_ids])
    y_scores = scores

    metrics["accuracy"].append(accuracy_score(y_true, y_pred))
    metrics["precision"].append(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"].append(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"].append(f1_score(y_true, y_pred, zero_division=0))
    metrics["auc"].append(roc_auc_score(y_true, y_scores))

for name, vals in metrics.items():
    mean_val = np.mean(vals) if vals else float("nan")
    print(f"{name:10s}: {mean_val:.4f}")

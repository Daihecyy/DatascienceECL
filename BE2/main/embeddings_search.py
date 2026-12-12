import faiss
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
    get_sentence_transformer_model,
    load_corpus,
    load_qrels,
    load_queries,
    load_test_final,
    write_embeddings,
)

np.random.seed(42)
TOP_K = 5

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

model_names = ["all-MiniLM-L6-v2", "all-distilroberta-v1"]
for model_name in model_names:
    print("Creating pickle file if necessary...")
    write_embeddings(model_name)
    df = pd.read_pickle(f"pickles/embeddings_{model_name}.pkl")

    metrics = {"accuracy": [], "precision": [], "recall": [], "f1": [], "auc": []}
    metrics_faiss = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }
    model = get_sentence_transformer_model(model_name)

    for q_idx, query_id in enumerate(query_ids):
        if query_id not in qrels_valid:
            continue

        truth_map = qrels_valid[query_id]
        sub_doc_ids = [doc_id for doc_id in truth_map]

        sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
        X_corpus_sub = df["embeddings_corpus"][sub_indices]
        X_queries_sub = df["embeddings_queries"][q_idx]

        scores = model.similarity(X_corpus_sub, X_queries_sub)
        scores = np.asarray(scores).reshape(-1)
        ranked_sub_indices = np.argsort(scores, descending=True)[:TOP_K]
        top_k_doc_ids = {sub_doc_ids[i] for i in ranked_sub_indices}

        y_true = np.array([truth_map[d_id] for d_id in sub_doc_ids])
        y_pred = np.array([1 if d_id in top_k_doc_ids else 0 for d_id in sub_doc_ids])
        y_scores = scores

        metrics["accuracy"].append(accuracy_score(y_true, y_pred))
        metrics["precision"].append(precision_score(y_true, y_pred))
        metrics["recall"].append(recall_score(y_true, y_pred))
        metrics["f1"].append(f1_score(y_true, y_pred))
        metrics["auc"].append(roc_auc_score(y_true, y_scores))

        xb = np.ascontiguousarray(X_corpus_sub, dtype="float32")
        xq = np.ascontiguousarray(X_queries_sub, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(xb)
        faiss.normalize_L2(xq)
        index = faiss.IndexFlatIP(xb.shape[1])
        index.add(xb)
        faiss_scores, faiss_indices = index.search(xq, TOP_K)
        top_k_faiss_doc_ids = {sub_doc_ids[int(i)] for i in faiss_indices[0] if i != -1}
        y_pred_faiss = np.array(
            [1 if d_id in top_k_faiss_doc_ids else 0 for d_id in sub_doc_ids]
        )
        metrics_faiss["accuracy"].append(accuracy_score(y_true, y_pred_faiss))
        metrics_faiss["precision"].append(precision_score(y_true, y_pred_faiss))
        metrics_faiss["recall"].append(recall_score(y_true, y_pred_faiss))
        metrics_faiss["f1"].append(f1_score(y_true, y_pred_faiss))

    print(f"=== Model {model_name} (SentenceTransformer) ===")
    for name, vals in metrics.items():
        print(f"{name:10s}: {np.mean(vals):.4f}")

    print(f"=== Model {model_name} (FAISS) ===")
    for name, vals in metrics_faiss.items():
        print(f"{name:10s}: {np.mean(vals):.4f}")


print("=== Writing solution file ===")
write_embeddings("all-distilroberta-v1")
df = pd.read_pickle("pickles/embeddings_all-distilroberta-v1.pkl")
model = get_sentence_transformer_model("all-distilroberta-v1")

test_final = load_test_final()
lines = ["RowId,query-id,corpus-id,score"]
i = 1
for q_idx, query_id in enumerate(test_final.keys()):
    sub_doc_ids = test_final[query_id]

    sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
    X_corpus_sub = df["embeddings_corpus"][sub_indices]
    X_queries_sub = df["embeddings_queries"][q_idx]

    scores = model.similarity(X_corpus_sub, X_queries_sub)
    scores = np.asarray(scores).reshape(-1)
    ranked_sub_indices = np.argsort(scores, descending=True)[:TOP_K]
    top_k_doc_ids = {sub_doc_ids[i] for i in ranked_sub_indices}

    y_pred = np.array([1 if d_id in top_k_doc_ids else 0 for d_id in sub_doc_ids])
    for doc_id in sub_doc_ids:
        lines.append(f"{i},{query_id},{doc_id},{1 if doc_id in top_k_doc_ids else 0}")
        i += 1

with open("submit.csv", "w") as f:
    for line in lines:
        f.write(line)
        f.write("\n")

import networkx as nx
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

edges = []
nodes = set()
for article_key, article in corpus.items():
    edges += [
        (cited_by_article, article_key)
        for cited_by_article in article["metadata"]["cited_by"] or []
        if cited_by_article in corpus
    ]

corpus_graph = nx.DiGraph(edges)
corpus_graph.add_nodes_from(corpus.keys())
centrality = nx.katz_centrality(corpus_graph)

write_embeddings("all-distilroberta-v1")
df = pd.read_pickle("pickles/embeddings_all-distilroberta-v1.pkl")
model = get_sentence_transformer_model("all-distilroberta-v1")


def weighted_average(id, centrality=None, successors=True, predecessors=True):
    id_nodes = [id]
    if successors:
        id_nodes += list(corpus_graph.successors(id))
    if predecessors:
        id_nodes += list(corpus_graph.predecessors(id))

    if centrality == None:
        return np.average(
            [df["embeddings_corpus"][doc_id_to_idx[id_node]] for id_node in id_nodes],
            axis=0,
        )

    centrality_scores = [centrality[id_node] for id_node in id_nodes]
    if np.sum(centrality_scores) == 0:
        return np.average(
            [df["embeddings_corpus"][doc_id_to_idx[id_node]] for id_node in id_nodes],
            axis=0,
        )
    else:
        return np.average(
            [df["embeddings_corpus"][doc_id_to_idx[id_node]] for id_node in id_nodes],
            axis=0,
            weights=centrality_scores,
        )


def measure(embedding):
    metrics = {"accuracy": [], "precision": [], "recall": [], "f1": [], "auc": []}
    for q_idx, query_id in enumerate(query_ids):
        if query_id not in qrels_valid:
            continue

        truth_map = qrels_valid[query_id]
        sub_doc_ids = [doc_id for doc_id in truth_map]

        sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
        X_corpus_sub = embedding[sub_indices]
        X_queries_sub = df["embeddings_queries"][q_idx]

        scores = model.similarity(X_corpus_sub, X_queries_sub)
        scores = np.asarray(scores).reshape(-1)
        ranked_sub_indexes = np.argsort(-scores)
        ranked_sub_indices = [sub_doc_ids[idx] for idx in ranked_sub_indexes]

        top_doc_ids = set()
        references = queries[query_id]["metadata"]["references"]
        nb_positive_articles = 5
        for reference in references:
            if reference in ranked_sub_indices:
                top_doc_ids.add(reference)
                ranked_sub_indices.remove(reference)
                nb_positive_articles -= 1

        query_date = queries[query_id]["metadata"]["year"]
        if query_date != None:
            for article_id in ranked_sub_indices:
                if (
                    corpus[article_id]["metadata"]["year"] != None
                    and corpus[article_id]["metadata"]["year"] > query_date
                ):
                    ranked_sub_indices.remove(article_id)

        top_doc_ids.update(ranked_sub_indices[:nb_positive_articles])

        y_true = np.array([truth_map[d_id] for d_id in sub_doc_ids])
        y_pred = np.array([1 if d_id in top_doc_ids else 0 for d_id in sub_doc_ids])
        y_scores = scores

        metrics["accuracy"].append(accuracy_score(y_true, y_pred))
        metrics["precision"].append(precision_score(y_true, y_pred))
        metrics["recall"].append(recall_score(y_true, y_pred))
        metrics["f1"].append(f1_score(y_true, y_pred))
        metrics["auc"].append(roc_auc_score(y_true, y_scores))

    for name, vals in metrics.items():
        print(f"{name:10s}: {np.mean(vals):.4f}")


methods = [
    {"name": "In-degree", "func": nx.in_degree_centrality},
    {"name": "Out-degree", "func": nx.out_degree_centrality},
    {"name": "Eigenvector", "func": nx.eigenvector_centrality},
    {"name": "Katz", "func": nx.katz_centrality},
    {"name": "Closeness", "func": nx.closeness_centrality},
]

cases = [
    {"name": "Successors and predecessors", "successors": True, "predecessors": True},
    {"name": "Successors only", "successors": True, "predecessors": False},
    {"name": "Predecessors only", "successors": False, "predecessors": True},
]

for case in cases:
    print(case["name"])

    embedding = np.array(
        [
            weighted_average(
                x, successors=case["successors"], predecessors=case["predecessors"]
            )
            for x in df["doc_ids"]
        ],
        dtype="float32",
    )
    print("=== Average ===")
    measure(embedding)

    for method in methods:
        graph_centrality = method["func"](corpus_graph)
        embedding = np.array(
            [
                weighted_average(
                    x,
                    centrality=graph_centrality,
                    successors=case["successors"],
                    predecessors=case["predecessors"],
                )
                for x in df["doc_ids"]
            ],
            dtype="float32",
        )
        print(f"=== {method['name']} ===")
        measure(embedding)

embedding = np.array(list(map(weighted_average, df["doc_ids"])), dtype="float32")

test_final = load_test_final()
lines = ["RowId,query-id,corpus-id,score"]
i = 1
for q_idx, query_id in enumerate(test_final.keys()):
    sub_doc_ids = test_final[query_id]
    nb_positive_articles = len(sub_doc_ids) - 25

    sub_indices = [doc_id_to_idx[d_id] for d_id in sub_doc_ids]
    X_corpus_sub = embedding[sub_indices]
    X_queries_sub = df["embeddings_queries"][q_idx]

    scores = model.similarity(X_corpus_sub, X_queries_sub)
    scores = np.asarray(scores).reshape(-1)
    ranked_sub_indexes = np.argsort(-scores)
    ranked_sub_indices = [sub_doc_ids[idx] for idx in ranked_sub_indexes]

    top_doc_ids = set()
    references = queries[query_id]["metadata"]["references"]
    for reference in references:
        if reference in ranked_sub_indices:
            top_doc_ids.add(reference)
            ranked_sub_indices.remove(reference)
            nb_positive_articles -= 1

    query_date = queries[query_id]["metadata"]["year"]
    if query_date != None:
        for article_id in ranked_sub_indices:
            if (
                corpus[article_id]["metadata"]["year"] != None
                and corpus[article_id]["metadata"]["year"] > query_date
            ):
                ranked_sub_indices.remove(article_id)

    top_doc_ids.update(ranked_sub_indices[:nb_positive_articles])

    y_pred = np.array([1 if d_id in top_doc_ids else 0 for d_id in sub_doc_ids])
    for doc_id in sub_doc_ids:
        lines.append(f"{i},{query_id},{doc_id},{1 if doc_id in top_doc_ids else 0}")
        i += 1

with open("submit.csv", "w") as f:
    for line in lines:
        f.write(line)
        f.write("\n")

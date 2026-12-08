import numpy as np
import networkx as nx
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


edges = []
nodes = set()
for article_key, article in corpus.items():
    edges += [
        (cited_by_article, article_key)
        for cited_by_article in article["metadata"]["cited_by"] or []
        if cited_by_article in corpus
    ]

corpus_graph = nx.DiGraph(edges)
nodes_n = len(corpus_graph.nodes())
print(len(corpus_graph.edges()) / nodes_n / (nodes_n - 1))
print(corpus_graph.in_degree())
in_degree = [d[1] for d in corpus_graph.in_degree()]
out_degree = [d[1] for d in corpus_graph.out_degree()]
print(np.mean(in_degree), np.std(in_degree))
print(np.mean(out_degree), np.std(out_degree))

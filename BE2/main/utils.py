import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import find
from sentence_transformers import SentenceTransformer

np.random.seed(42)


def extract_texts(
    corpus: dict[str, dict], keys: tuple[str, ...] = ("title",)
) -> list[str]:
    texts = [
        " ".join(document[key].strip() for key in keys) for document in corpus.values()
    ]
    return texts


def print_feats(v, features, top_n=30):
    # cette fonction permet d'afficher une "jolie" représentation du vecteur v
    # ARGS :
    #   v : le vecteur à afficher (par ex. une ligne de la matrice X)
    #   features : le vocabulaire
    #   top_n : le nombre de mots maximum à afficher
    _, ids, values = find(v)
    feats = [(ids[i], values[i], features[ids[i]]) for i in range(len(list(ids)))]
    top_feats = sorted(feats, key=lambda x: x[1], reverse=True)[0:top_n]
    return pd.DataFrame(
        {"word": [t[2] for t in top_feats], "value": [t[1] for t in top_feats]}
    )


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_corpus(file_path: str = "corpus.jsonl") -> dict[str, dict]:
    """
    Load corpus data from JSONL file.
    Returns dictionary mapping document IDs to document data.
    """
    lines = read_jsonl(file_path)
    return {record.pop("_id"): record for record in lines}


def load_queries(file_path: str = "queries.jsonl") -> dict[str, dict]:
    """
    Load query data from JSONL file.
    Returns dictionary mapping query IDs to query data.
    """
    lines = read_jsonl(file_path)
    return {record.pop("_id"): record for record in lines}


def load_qrels(file_path: str = "valid.tsv") -> dict[str, dict[str, int]]:
    """
    Load relevance judgments from TSV file.
    Returns dictionary mapping query IDs to candidate relevance scores.
    """
    with open(file_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    rows = [line.split("\t") for line in lines[1:] if line.strip()]

    qrels = defaultdict(dict)
    counts = defaultdict(int)
    for query_id, corpus_id, score in rows:
        qrels[query_id][corpus_id] = int(score)
        counts[query_id] += 1

    # Cleaning malformed data
    for query_id, count in counts.items():
        if count != 30:
            del qrels[query_id]

    return qrels


def load_test_final(file_path: str = "test_final.tsv") -> dict[str, list[str]]:
    with open(file_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    rows = [line.split("\t") for line in lines[1:] if line.strip()]

    test_final = defaultdict(list)
    for query_id, corpus_id, _score in rows:
        test_final[query_id].append(corpus_id)

    return test_final


def get_sentence_transformer_model(model_name):
    model_filename = f"pickles/{model_name}.pkl"
    if os.path.exists(model_filename):
        print("Transformer model already saved")
        with open(model_filename, "rb") as f:
            data = pickle.load(f)
        return data["transformer_model"]

    transformer_model = SentenceTransformer(model_name)
    with open(model_filename, "wb") as f:
        pickle.dump({"transformer_model": transformer_model}, f)

    return transformer_model


def write_embeddings(model_name: str) -> None:
    embeddings_filename = f"pickles/embeddings_{model_name}.pkl"
    if os.path.exists(embeddings_filename):
        print("File already exists")
        return

    corpus = load_corpus()
    queries = load_queries()
    doc_ids = list(corpus.keys())
    query_ids = list(queries.keys())

    corpus_texts = [
        f"{corpus[d]['title']} {corpus[d].get('text', '')}" for d in doc_ids
    ]
    query_texts = [queries[q]["text"] for q in query_ids]

    print("Encoding requests...")
    model = get_sentence_transformer_model(model_name)
    embeddings_queries = model.encode(
        query_texts, batch_size=64, show_progress_bar=True
    )

    print("Encoding corpus...")
    embeddings_corpus = model.encode(
        corpus_texts, batch_size=64, show_progress_bar=True
    )

    with open(embeddings_filename, "wb") as f:
        pickle.dump(
            {
                "doc_ids": doc_ids,
                "embeddings_corpus": embeddings_corpus,
                "query_ids": query_ids,
                "embeddings_queries": embeddings_queries,
            },
            f,
        )
    print("File saved as", embeddings_filename)

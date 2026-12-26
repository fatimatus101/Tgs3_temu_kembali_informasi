"""Tahap 7 - Evaluasi retrieval: Precision@k, Recall@k, F1@k, dan perbandingan ranking."""
import pandas as pd
from preprocessing import preprocess_text


def load_queries(path):
    q = pd.read_csv(path)
    q["relevant"] = q["relevant_doc_ids"].apply(lambda s: set(s.split(";")))
    return q


def prf(ranked_ids, relevant, k):
    top = ranked_ids[:k]
    hit = len(set(top) & relevant)
    p = hit / k
    r = hit / len(relevant) if relevant else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def evaluate(engine, queries, ks=(5, 10)):
    rows = []
    for q in queries.itertuples():
        terms = preprocess_text(q.query)
        for m, ret in (("TF-IDF", engine.tfidf), ("BM25", engine.bm25)):
            ranked = [d for d, _ in ret.search(terms, 10)]
            row = {"query_id": q.query_id, "query": q.query, "metode": m, "n_relevan": len(q.relevant)}
            for k in ks:
                row[f"P@{k}"], row[f"R@{k}"], row[f"F1@{k}"] = prf(ranked, q.relevant, k)
            rows.append(row)
    return pd.DataFrame(rows)


def compare_rankings(engine, query, k=10):
    """Perbedaan ranking TF-IDF vs BM25 untuk satu query."""
    terms = preprocess_text(query)
    a = [d for d, _ in engine.tfidf.search(terms, k)]
    b = [d for d, _ in engine.bm25.search(terms, k)]
    union = list(dict.fromkeys(a + b))
    rows = [{"doc_id": d, "judul": engine.df.loc[d, "title"][:55],
             "rank_TFIDF": a.index(d) + 1 if d in a else None,
             "rank_BM25": b.index(d) + 1 if d in b else None,
             "panjang_dok": engine.index.doc_len[d]} for d in union]
    return pd.DataFrame(rows), len(set(a) & set(b))

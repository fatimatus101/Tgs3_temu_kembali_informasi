"""Tahap 4 - Metrik evaluasi: Precision@K, Recall@K, MRR, MAP.

Semua metrik dihitung dari peringkat LENGKAP (seluruh dokumen) agar MRR dan MAP tidak terpotong.
"""
import pandas as pd


def precision_at_k(ranked, rel, k):
    return sum(d in rel for d in ranked[:k]) / k


def recall_at_k(ranked, rel, k):
    return sum(d in rel for d in ranked[:k]) / len(rel) if rel else 0.0


def reciprocal_rank(ranked, rel):
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked, rel):
    hit, total = 0, 0.0
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            hit += 1
            total += hit / i
    return total / len(rel) if rel else 0.0


def evaluate(rankings, queries, k=5):
    """rankings: {metode: {query_id: [doc_id,...]}}; queries: DataFrame dengan kolom relevant (set)."""
    rows = []
    for method, per_q in rankings.items():
        for q in queries.itertuples():
            r = per_q[q.query_id]
            rows.append({"metode": method, "query_id": q.query_id, "tipe": q.tipe,
                         f"P@{k}": precision_at_k(r, q.relevant, k),
                         f"R@{k}": recall_at_k(r, q.relevant, k),
                         "RR": reciprocal_rank(r, q.relevant),
                         "AP": average_precision(r, q.relevant)})
    return pd.DataFrame(rows)


def summarize(detail, k=5):
    cols = [f"P@{k}", f"R@{k}", "RR", "AP"]
    s = detail.groupby("metode")[cols].mean().rename(columns={"RR": "MRR", "AP": "MAP"})
    return s


def load_queries(path):
    q = pd.read_csv(path)
    q["relevant"] = q["relevant_doc_ids"].apply(lambda s: set(s.split(";")))
    return q

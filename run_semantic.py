"""Evaluasi Tugas 3: TF-IDF vs BM25 vs Semantic vs Hybrid (RRF) pada query & ground truth yang sama.

  python run_semantic.py                 # memakai model asli (perlu internet saat pertama kali)
  python run_semantic.py --stub          # uji alur tanpa model (HASIL TIDAK UNTUK LAPORAN)
  python run_semantic.py --model intfloat/multilingual-e5-small --qp "query: " --pp "passage: "
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np, pandas as pd
from search_engine import SearchEngine
from preprocessing import preprocess_text
from semantic import SemanticRetriever, STEmbedder, StubEmbedder, DEFAULT_MODEL
from hybrid import rrf
from metrics import evaluate, summarize, load_queries

ap = argparse.ArgumentParser()
ap.add_argument("--stub", action="store_true")
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--qp", default="")
ap.add_argument("--pp", default="")
ap.add_argument("--nochunk", action="store_true", help="satu embedding per dokumen (terpotong ~128 token)")
ap.add_argument("--k", type=int, default=5)
args = ap.parse_args()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
if "e5" in args.model and not args.qp:
    args.qp, args.pp = "query: ", "passage: "      

engine = SearchEngine.from_preprocessed("data/dataset_preprocessed.csv")
emb = StubEmbedder() if args.stub else STEmbedder(args.model, args.qp, args.pp)
tag = "stub" if args.stub else args.model.split("/")[-1]
sem = SemanticRetriever(engine.df.reset_index(drop=True), emb, chunk=not args.nochunk,
                        cache_path=f"index/emb_{tag}_{'doc' if args.nochunk else 'chunk'}.npz")
Q = load_queries("evaluation/queries.csv")
all_ids = engine.df["doc_id"].tolist()

def full(ret_scores):
    """Lengkapi peringkat dengan dokumen yang tidak punya skor (skor 0) agar peringkat lengkap."""
    ranked = [d for d, _ in ret_scores]
    return ranked + [d for d in all_ids if d not in set(ranked)]

R = {"TF-IDF": {}, "BM25": {}, "Semantic": {}, "Hybrid (BM25+Semantic)": {}}
for q in Q.itertuples():
    t = preprocess_text(q.query)
    R["TF-IDF"][q.query_id] = full(engine.tfidf.search(t, len(all_ids)))
    R["BM25"][q.query_id] = full(engine.bm25.search(t, len(all_ids)))
    R["Semantic"][q.query_id] = [d for d, _ in sem.rank_all(q.query)]
    R["Hybrid (BM25+Semantic)"][q.query_id] = [d for d, _ in rrf([R["BM25"][q.query_id], R["Semantic"][q.query_id]])]

os.makedirs("output", exist_ok=True)
det = evaluate(R, Q, args.k)
det.to_csv(f"output/evaluasi_detail_{tag}.csv", index=False)
print(f"Model: {emb.model_name} | passage: {len(sem.passages)} | K={args.k} | query: {len(Q)}")
print("\n=== Semua query ===");           print(summarize(det, args.k).round(3))
for tipe in ["leksikal", "parafrase"]:
    print(f"\n=== Query {tipe} ({(Q.tipe == tipe).sum()} query) ===")
    print(summarize(det[det.tipe == tipe], args.k).round(3))
summarize(det, args.k).round(4).to_csv(f"output/evaluasi_ringkas_{tag}.csv")

# query dengan selisih AP terbesar antara Semantic dan BM25
ap_t = det.pivot(index="query_id", columns="metode", values="AP")
ap_t["selisih (Sem-BM25)"] = ap_t["Semantic"] - ap_t["BM25"]
ap_t["query"] = Q.set_index("query_id")["query"]
print("\n=== Selisih AP terbesar (Semantic - BM25) ===")
print(ap_t.sort_values("selisih (Sem-BM25)").round(3)[["query", "BM25", "Semantic", "selisih (Sem-BM25)"]].iloc[[0, 1, 2, -3, -2, -1]].to_string())

# contoh Top-5 untuk dua query
for qid in ["Q16", "Q17"]:
    q = Q[Q.query_id == qid].iloc[0]
    print(f"\n--- {qid}: {q.query}  | relevan: {sorted(q.relevant)}")
    for name in R:
        print(f"{name:24s}", [("*" if d in q.relevant else "") + d for d in R[name][qid][:5]])

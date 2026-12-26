import re, csv, nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code
LOCAL = re.compile(r"^from (preprocessing|indexing|tfidf_retrieval|bm25|boolean_retrieval|search_engine|semantic|hybrid|metrics) import .*\n", re.M)
def src(n): return LOCAL.sub("", open(f"src/{n}.py", encoding="utf-8").read()).strip() + "\n"
qcsv = open("evaluation/queries.csv", encoding="utf-8").read()

C = [
md("# Tugas 3 – Modern IR: Semantic Search vs BM25 (Temu Kembali Informasi)\nKoleksi: 103 artikel detikINET (Tugas 1). Pembanding klasik: TF-IDF + cosine dan BM25 (Tugas 2). Pengayaan: Hybrid Search (RRF).\n\nJalankan sel dari atas ke bawah. Tiap sel bisa disalin sendiri. Pada Colab, pilih **Runtime → Run all**; unduhan model terjadi saat sel embedding pertama dijalankan."),
md("## 0. Instalasi, konfigurasi, dan unggah dataset"),
code("!pip -q install Sastrawi sentence-transformers"),
code("from google.colab import files\nuploaded = files.upload()   # pilih dataset_crawling_teknologi.csv (hasil Tugas 1)"),
code("DATA_PATH = 'dataset_crawling_teknologi.csv'\nMODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'\nQUERY_PREFIX, PASSAGE_PREFIX = '', ''   # model e5 memakai 'query: ' dan 'passage: '\nUSE_STUB = False                        # JANGAN diubah; True hanya untuk uji alur tanpa internet\nK = 5                                   # nilai K konsisten untuk semua metode\nimport pandas as pd, numpy as np"),
md("## 1. Persiapan dataset dan prapemrosesan (untuk metode klasik)\nCase folding, normalisasi, tokenisasi, stopword, stemming Sastrawi; dokumen kosong/duplikat dibuang. Proses stemming memakan ±3 menit."),
code(src("preprocessing")),
code(src("indexing")),
code(src("tfidf_retrieval")),
code(src("bm25")),
code(src("boolean_retrieval")),
code(src("search_engine")),
code("df_raw = pd.read_csv(DATA_PATH)\nengine = SearchEngine.from_csv(DATA_PATH)\nprint(engine.stats)\nprint('Kolom:', list(df_raw.columns))\nengine.df[['doc_id', 'title']].head()"),
md("## 2. Semantic Search\nModel embedding Sentence-Transformers mengubah teks menjadi vektor; kemiripan dihitung dengan cosine similarity. Dokumen dipotong menjadi passage ±80 kata karena model hanya membaca ±128 token; skor dokumen = skor passage terbaik."),
code(src("semantic")),
code("import sentence_transformers, sys\nprint('Python', sys.version.split()[0], '| sentence-transformers', sentence_transformers.__version__)\nemb = StubEmbedder() if USE_STUB else STEmbedder(MODEL_NAME, QUERY_PREFIX, PASSAGE_PREFIX)\nsem = SemanticRetriever(engine.df.reset_index(drop=True), emb, chunk=True)\nprint('Model:', emb.model_name, '| jumlah passage:', len(sem.passages), '| dimensi:', sem.emb.shape[1])"),
code("# contoh Top-5 Semantic Search\nq = 'ponsel yang layarnya bisa dilipat'\nfor r in sem.search(q, 5):\n    print(f\"{r['rank']}. [{r['doc_id']}] skor={r['score']:.4f} | {engine.df.loc[r['doc_id'], 'title']}\")\n    print('    ', r['passage'][:160], '...')"),
md("## 3. Hybrid Search (pengayaan) – Reciprocal Rank Fusion"),
code(src("hybrid")),
md("## 4. Query dan ground truth (sama untuk semua metode)\n14 query leksikal (Tugas 2) + 8 query parafrase. Relevansi dinilai manual berdasarkan topik utama artikel."),
code("import pandas as pd\nfrom io import StringIO\nqueries_csv = '''" + qcsv + "'''\nQ = pd.read_csv(StringIO(queries_csv))\nQ['relevant'] = Q['relevant_doc_ids'].apply(lambda s: set(s.split(';')))\nQ[['query_id', 'query', 'tipe', 'relevant_doc_ids']]"),
md("## 5. Evaluasi: Precision@K, Recall@K, MRR, MAP"),
code(src("metrics")),
code("all_ids = engine.df['doc_id'].tolist()\ndef full(scores):\n    ranked = [d for d, _ in scores]\n    return ranked + [d for d in all_ids if d not in set(ranked)]\n\nR = {'TF-IDF': {}, 'BM25': {}, 'Semantic': {}, 'Hybrid (BM25+Semantic)': {}}\nfor q in Q.itertuples():\n    t = preprocess_text(q.query)\n    R['TF-IDF'][q.query_id] = full(engine.tfidf.search(t, len(all_ids)))\n    R['BM25'][q.query_id] = full(engine.bm25.search(t, len(all_ids)))\n    R['Semantic'][q.query_id] = [d for d, _ in sem.rank_all(q.query)]\n    R['Hybrid (BM25+Semantic)'][q.query_id] = [d for d, _ in rrf([R['BM25'][q.query_id], R['Semantic'][q.query_id]])]\n\ndet = evaluate(R, Q, K)\nprint('=== Semua query ===');  display(summarize(det, K).round(3))\nfor tipe in ['leksikal', 'parafrase']:\n    print(f'=== Query {tipe} ===');  display(summarize(det[det.tipe == tipe], K).round(3))"),
code("# hasil per query (AP) dan selisih Semantic - BM25\nap = det.pivot(index='query_id', columns='metode', values='AP')\nap['selisih (Sem-BM25)'] = ap['Semantic'] - ap['BM25']\nap['query'] = Q.set_index('query_id')['query']\nap.sort_values('selisih (Sem-BM25)').round(3)[['query', 'BM25', 'Semantic', 'Hybrid (BM25+Semantic)', 'selisih (Sem-BM25)']]"),
md("## 6. Perbandingan hasil: contoh query yang berbeda"),
code("def banding(qid, n=5):\n    q = Q[Q.query_id == qid].iloc[0]\n    print(f'{qid}: {q.query}\\nRelevan: {sorted(q.relevant)}')\n    for name in R:\n        print(f'  {name:24s}', [('*' if d in q.relevant else '') + d for d in R[name][qid][:n]])\n    print('  (* = relevan)\\n')\nfor qid in ['Q16', 'Q17', 'Q20', 'Q2']:\n    banding(qid)"),
md("## 7. Prototipe pencarian interaktif"),
code("def cari(query, metode='Semantic', k=5):\n    if metode == 'Semantic':\n        hasil = sem.search(query, k)\n        for r in hasil:\n            print(f\"{r['rank']}. [{r['doc_id']}] {engine.df.loc[r['doc_id'], 'title']}\\n   skor={r['score']:.4f} | {engine.df.loc[r['doc_id'], 'url']}\\n   {r['passage'][:200]}...\\n\")\n    else:\n        engine.show(query, 'bm25' if metode == 'BM25' else 'tfidf', k)\n\ncari('tarif langganan internet di rumah dianggap terlalu mahal')"),
code("query = input('Query: ')\ncari(query, 'Semantic', 5)"),
md("## 8. Catatan\n- Sistem menghitung kedekatan representasi vektor, bukan memahami makna seperti manusia.\n- Perbandingan hanya berlaku untuk koleksi 103 artikel dan 22 query ini; jangan digeneralisasi.\n- Cantumkan versi pustaka yang tercetak di sel 2 pada laporan."),
]
nb = new_notebook(cells=C); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Tugas3_IR_SemanticSearch.ipynb")
test = "\n\n".join(c.source for c in C if c.cell_type == "code" and "google.colab" not in c.source and "pip -q" not in c.source and "input(" not in c.source)
test = test.replace("USE_STUB = False", "USE_STUB = True").replace("DATA_PATH = 'dataset_crawling_teknologi.csv'", "DATA_PATH = 'data/dataset_crawling_ir.csv'")
test = test.replace("import sentence_transformers, sys", "import sys").replace("print('Python', sys.version.split()[0], '| sentence-transformers', sentence_transformers.__version__)", "print('Python', sys.version.split()[0])")
test = test.replace("display(", "print(")
open("/tmp/nb3_test.py", "w", encoding="utf-8").write(test)

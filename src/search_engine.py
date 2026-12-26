"""Tahap 6 - Mesin pencari sederhana: query -> prapemrosesan -> kandidat -> skor -> ranking -> Top-k."""
import pandas as pd
from preprocessing import preprocess_text, preprocess_dataframe
from indexing import InvertedIndex
from tfidf_retrieval import TFIDFRetriever
from bm25 import BM25Retriever
from boolean_retrieval import BooleanRetriever


class SearchEngine:
    def __init__(self, df_clean, k1=1.2, b=0.75):
        self.df = df_clean.set_index("doc_id", drop=False)
        tokens = {r.doc_id: r.tokens.split() for r in df_clean.itertuples()}
        self.index = InvertedIndex().build(tokens)
        self.tfidf = TFIDFRetriever(self.index)
        self.bm25 = BM25Retriever(self.index, k1, b)
        self.boolean = BooleanRetriever(self.index)

    @classmethod
    def from_csv(cls, path, **kw):
        df, stats = preprocess_dataframe(pd.read_csv(path))
        eng = cls(df, **kw)
        eng.stats = stats
        return eng

    @classmethod
    def from_preprocessed(cls, path, **kw):
        """Muat dataset yang sudah diprapemroses (jauh lebih cepat karena tanpa stemming ulang)."""
        return cls(pd.read_csv(path).fillna(""), **kw)

    def snippet(self, doc_id, query_terms, width=30):
        words = self.df.loc[doc_id, "content"].split()
        for i, w in enumerate(words):
            toks = preprocess_text(w)
            if toks and toks[0] in query_terms:
                s = max(0, i - 8)
                return ("..." if s else "") + " ".join(words[s:s + width]) + "..."
        return " ".join(words[:width]) + "..."

    def search(self, query, method="bm25", k=10):
        terms = preprocess_text(query)
        if not terms:
            return []
        retriever = self.bm25 if method == "bm25" else self.tfidf
        hasil = retriever.search(terms, k)
        out = []
        for rank, (d, s) in enumerate(hasil, 1):
            row = self.df.loc[d]
            out.append({"rank": rank, "doc_id": d, "title": row.title, "url": row.url,
                        "score": round(s, 4), "snippet": self.snippet(d, set(terms))})
        return out

    def show(self, query, method="bm25", k=5):
        print(f"Query: '{query}' -> token: {preprocess_text(query)} | metode: {method.upper()} | Top-{k}")
        hasil = self.search(query, method, k)
        if not hasil:
            print("Tidak ditemukan dokumen yang sesuai dengan query. Coba gunakan kata kunci lain.")
            return hasil
        for r in hasil:
            print(f"\n{r['rank']}. [{r['doc_id']}] {r['title']}\n   {r['url']}\n   skor: {r['score']}\n   {r['snippet']}")
        return hasil

"""Tahap 3 & 4 - TF-IDF, Vector Space Model, dan Cosine Similarity (implementasi sendiri).

  TF     = 1 + ln(tf)            (sublinear TF; 0 jika term tidak ada)
  IDF    = ln(N / df) + 1
  TFIDF  = TF x IDF
  cosine = (q . d) / (|q| |d|)
"""
import math
from collections import Counter, defaultdict


class TFIDFRetriever:
    def __init__(self, index):
        self.index = index
        N = index.N
        self.idf = {t: math.log(N / len(p)) + 1 for t, p in index.postings.items()}
        # panjang (norma) vektor tiap dokumen, dihitung sekali saat inisialisasi
        sq = defaultdict(float)
        for t, p in index.postings.items():
            for d, tf in p.items():
                sq[d] += (self.tf_weight(tf) * self.idf[t]) ** 2
        self.doc_norm = {d: math.sqrt(v) for d, v in sq.items()}

    @staticmethod
    def tf_weight(tf):
        return 1 + math.log(tf) if tf > 0 else 0.0

    def weight(self, term, doc_id):
        return self.tf_weight(self.index.tf(term, doc_id)) * self.idf.get(term, 0.0)

    def query_vector(self, tokens):
        """Vektor query di ruang term; term di luar kosakata diabaikan."""
        return {t: self.tf_weight(c) * self.idf[t] for t, c in Counter(tokens).items() if t in self.idf}

    def doc_vector(self, doc_id):
        return {t: self.weight(t, doc_id) for t, p in self.index.postings.items() if doc_id in p}

    def search(self, tokens, k=10):
        qv = self.query_vector(tokens)
        if not qv:
            return []
        q_norm = math.sqrt(sum(w * w for w in qv.values()))
        dot = defaultdict(float)
        for t, wq in qv.items():                       # hanya lewat postings term query
            for d, tf in self.index.postings[t].items():
                dot[d] += wq * self.tf_weight(tf) * self.idf[t]
        scores = {d: s / (q_norm * self.doc_norm[d]) for d, s in dot.items()}
        return sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))[:k]

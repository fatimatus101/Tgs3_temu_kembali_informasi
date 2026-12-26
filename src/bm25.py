"""Tahap 5 - BM25 Okapi (implementasi sendiri).

  IDF(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
  skor(d,q)= sum_t IDF(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))
"""
import math
from collections import defaultdict


class BM25Retriever:
    def __init__(self, index, k1=1.2, b=0.75):
        self.index, self.k1, self.b = index, k1, b
        N = index.N
        self.idf = {t: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in index.postings.items()}

    def term_score(self, term, doc_id, tf=None):
        tf = self.index.tf(term, doc_id) if tf is None else tf
        if tf == 0 or term not in self.idf:
            return 0.0
        dl = self.index.doc_len[doc_id]
        norm = self.k1 * (1 - self.b + self.b * dl / self.index.avgdl)
        return self.idf[term] * tf * (self.k1 + 1) / (tf + norm)

    def search(self, tokens, k=10):
        scores = defaultdict(float)
        for t in set(tokens):                          # tiap term query dihitung sekali
            for d, tf in self.index.postings.get(t, {}).items():
                scores[d] += self.term_score(t, d, tf)
        return sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))[:k]

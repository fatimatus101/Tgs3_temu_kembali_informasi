"""Tahap 2 - Inverted index: term -> postings list {doc_id: TF}."""
import json
from collections import Counter, defaultdict


class InvertedIndex:
    def __init__(self):
        self.postings = {}      # term -> {doc_id: tf}
        self.doc_len = {}       # doc_id -> jumlah token
        self.N = 0
        self.avgdl = 0.0

    def build(self, doc_tokens):
        """doc_tokens: dict {doc_id: [token, ...]}"""
        postings = defaultdict(dict)
        for doc_id, tokens in doc_tokens.items():
            for term, tf in Counter(tokens).items():
                postings[term][doc_id] = tf
            self.doc_len[doc_id] = len(tokens)
        self.postings = dict(sorted(postings.items()))
        self.N = len(doc_tokens)
        self.avgdl = sum(self.doc_len.values()) / max(self.N, 1)
        return self

    # --- akses dasar ---
    def df(self, term):
        return len(self.postings.get(term, {}))

    def tf(self, term, doc_id):
        return self.postings.get(term, {}).get(doc_id, 0)

    def postings_list(self, term):
        """Daftar doc_id yang memuat term (terurut numerik)."""
        return sorted(self.postings.get(term, {}), key=lambda d: int(d[1:]))

    def candidates(self, terms):
        """Dokumen kandidat = gabungan postings semua term query (hanya dokumen ini yang dihitung)."""
        cand = set()
        for t in terms:
            cand |= set(self.postings.get(t, {}))
        return cand

    # --- simpan / muat ---
    def save(self, path):
        data = {"N": self.N, "avgdl": self.avgdl, "doc_len": self.doc_len,
                "index": {t: {"df": len(p), "postings": p} for t, p in self.postings.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        idx = cls()
        idx.N, idx.avgdl, idx.doc_len = data["N"], data["avgdl"], data["doc_len"]
        idx.postings = {t: v["postings"] for t, v in data["index"].items()}
        return idx

"""Tahap 2 - Semantic Search: embedding Sentence-Transformers + cosine similarity.

Dokumen dipecah menjadi potongan (passage) karena model embedding hanya membaca sekitar
128 token pertama. Skor dokumen = skor passage terbaiknya (max-pooling).
"""
import re
import zlib
import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


def split_passages(text, words=80, stride=60):
    """Potong teks menjadi jendela kata yang saling tumpang-tindih."""
    w = str(text).split()
    if len(w) <= words:
        return [" ".join(w)]
    out = []
    for start in range(0, len(w), stride):
        out.append(" ".join(w[start:start + words]))
        if start + words >= len(w):
            break
    return out


class STEmbedder:
    """Pembungkus SentenceTransformer. Vektor dinormalisasi sehingga dot product = cosine."""

    def __init__(self, model_name=DEFAULT_MODEL, query_prefix="", passage_prefix=""):
        from sentence_transformers import SentenceTransformer  # impor di sini agar app tetap ringan
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.qp, self.pp = query_prefix, passage_prefix
        if "e5" in model_name.lower() and not (query_prefix or passage_prefix):
            self.qp, self.pp = "query: ", "passage: "      # model e5 wajib memakai awalan ini

    def encode_queries(self, texts):
        return self.model.encode([self.qp + t for t in texts], convert_to_numpy=True,
                                 normalize_embeddings=True, batch_size=32)

    def encode_passages(self, texts, show_progress=True):
        return self.model.encode([self.pp + t for t in texts], convert_to_numpy=True,
                                 normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=show_progress)


class StubEmbedder:
    """HANYA UNTUK PENGUJIAN ALUR (tanpa internet): embedding hashing bag-of-words.
    Bukan model semantik; jangan dipakai untuk hasil laporan."""
    model_name = "stub-hashing"

    def __init__(self, dim=256):
        self.dim = dim

    def _enc(self, texts):
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                m[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(n, 1e-9)

    def encode_queries(self, texts):
        return self._enc(texts)

    def encode_passages(self, texts, show_progress=True):
        return self._enc(texts)


class SemanticRetriever:
    def __init__(self, df, embedder, chunk=True, words=80, stride=60, cache_path=None):
        self.embedder, self.df = embedder, df.set_index("doc_id", drop=False)
        self.doc_ids = df["doc_id"].tolist()
        self.passages, self.p_doc = [], []
        for i, r in enumerate(df.itertuples()):
            title = str(r.title)
            parts = split_passages(r.content, words, stride) if chunk else [str(r.content)]
            for p in parts:
                self.passages.append(f"{title}. {p}")   # judul ikut agar tiap potongan punya konteks
                self.p_doc.append(i)
        self.p_doc = np.array(self.p_doc)
        self.emb = self._load_or_build(cache_path, chunk, words, stride)

    def _load_or_build(self, cache_path, chunk, words, stride):
        sig = f"{self.embedder.model_name}|{chunk}|{words}|{stride}|{len(self.passages)}"
        if cache_path:
            try:
                z = np.load(cache_path, allow_pickle=False)
                if str(z["sig"]) == sig:
                    return z["emb"]
            except Exception:
                pass
        emb = self.embedder.encode_passages(self.passages)
        if cache_path:
            np.savez(cache_path, emb=emb, sig=np.array(sig))
        return emb

    def scores(self, query):
        """Skor cosine tiap dokumen (max atas passage-nya) + indeks passage terbaik."""
        q = self.embedder.encode_queries([query])[0]
        sims = self.emb @ q
        best = np.full(len(self.doc_ids), -1.0)
        best_p = np.zeros(len(self.doc_ids), dtype=int)
        for pi, (d, s) in enumerate(zip(self.p_doc, sims)):
            if s > best[d]:
                best[d], best_p[d] = s, pi
        return best, best_p

    def rank_all(self, query):
        """Seluruh dokumen terurut: [(doc_id, skor)]."""
        best, _ = self.scores(query)
        order = np.argsort(-best, kind="stable")
        return [(self.doc_ids[i], float(best[i])) for i in order]

    def search(self, query, k=5):
        best, best_p = self.scores(query)
        order = np.argsort(-best, kind="stable")[:k]
        return [{"rank": r + 1, "doc_id": self.doc_ids[i], "score": float(best[i]),
                 "passage": self.passages[best_p[i]]} for r, i in enumerate(order)]
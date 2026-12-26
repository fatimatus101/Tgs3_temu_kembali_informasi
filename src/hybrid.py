"""Pengayaan - Hybrid Search dengan Reciprocal Rank Fusion: RRF(d) = sum 1 / (k + rank_i(d))."""


def rrf(rankings, k=60):
    """rankings: list daftar doc_id terurut. Mengembalikan [(doc_id, skor_rrf)] terurut."""
    fused = {}
    for ranked in rankings:
        for r, d in enumerate(ranked, start=1):
            fused[d] = fused.get(d, 0.0) + 1.0 / (k + r)
    return sorted(fused.items(), key=lambda x: (-x[1], int(x[0][1:])))

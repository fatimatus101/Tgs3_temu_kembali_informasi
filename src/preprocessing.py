"""Tahap 1 - Prapemrosesan teks Bahasa Indonesia.

Alur: case folding -> normalisasi -> tokenisasi -> stopword removal -> stemming (Sastrawi).
Fungsi yang sama dipakai untuk dokumen DAN query agar konsisten.
"""
import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_stemmer = StemmerFactory().create_stemmer()
_stem_cache = {}          # cache agar kata yang sama tidak di-stem berulang kali

# Stopword bawaan Sastrawi + beberapa kata yang sangat umum di berita detikINET
EXTRA_STOPWORDS = {"detikinet", "detik", "dikutip", "ujar", "kata", "mengatakan",
                   "menyebut", "menurut", "jakarta", "yakni"}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS

# Normalisasi istilah (frasa/sinonim/ejaan) agar variasi penulisan menjadi satu bentuk
NORMALIZATION = [
    (r"\bkecerdasan buatan\b", " ai "),
    (r"\bartificial intelligence\b", " ai "),
    (r"\bwi-fi\b", " wifi "),
    (r"\be-mail\b", " email "),
    (r"\bhandphone\b|\bsmartphone\b|\bhp\b", " ponsel "),
    (r"\bperetas\b", " hacker "),
    (r"&", " dan "),
]


def case_folding(text):
    return str(text).lower()


def normalize(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)          # buang URL
    for pattern, repl in NORMALIZATION:
        text = re.sub(pattern, repl, text)
    return text


def tokenize(text):
    # ambil deretan huruf/angka; "5g", "m5", "4k" tetap utuh karena alfanumerik
    return re.findall(r"[a-z0-9]+", text)


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and not t.isdigit() and len(t) > 1]


def stem_token(token):
    if token not in _stem_cache:
        _stem_cache[token] = _stemmer.stem(token)
    return _stem_cache[token]


def preprocess_text(text, stem=True):
    """Mengembalikan list token hasil prapemrosesan."""
    text = case_folding(text)
    text = normalize(text)
    tokens = remove_stopwords(tokenize(text))
    return [stem_token(t) for t in tokens] if stem else tokens


def preprocess_steps(text):
    """Menampilkan hasil tiap tahap (untuk contoh sebelum-sesudah di laporan)."""
    s1 = case_folding(text)
    s2 = normalize(s1)
    s3 = tokenize(s2)
    s4 = remove_stopwords(s3)
    s5 = [stem_token(t) for t in s4]
    return {"1. case folding": s1, "2. normalisasi": s2, "3. tokenisasi": s3,
            "4. stopword removal": s4, "5. stemming": s5}


def preprocess_dataframe(df):
    """Bersihkan data (kosong & duplikat) lalu tambahkan kolom token hasil prapemrosesan."""
    stats = {"jumlah_awal": len(df)}
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)

    kosong = df["content"].str.strip().str.len() == 0
    stats["dokumen_kosong"] = int(kosong.sum())
    df = df[~kosong]

    dup_url = df.duplicated("url", keep="first")
    df = df[~dup_url]
    dup_isi = df.duplicated("content", keep="first")
    stats["duplikat_url"] = int(dup_url.sum())
    stats["duplikat_isi"] = int(dup_isi.sum())
    stats["id_duplikat_dibuang"] = df[dup_isi]["doc_id"].tolist()
    df = df[~dup_isi].reset_index(drop=True)

    # judul ikut diindeks karena biasanya memuat kata kunci utama artikel
    df["text"] = df["title"] + ". " + df["content"]

    # case folding eksplisit: seluruh teks dijadikan huruf kecil dan disimpan di kolom tersendiri
    # (kolom asli title/content tetap dipertahankan agar snippet di hasil pencarian terbaca normal)
    df["title_lower"] = df["title"].apply(case_folding)
    df["content_lower"] = df["content"].apply(case_folding)
    df["text_lower"] = df["text"].apply(case_folding)

    df["tokens"] = df["text_lower"].apply(lambda t: " ".join(preprocess_text(t)))
    df["n_tokens"] = df["tokens"].str.split().str.len()
    stats["jumlah_akhir"] = len(df)
    return df, stats

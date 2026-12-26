<div align="center">

# Temu Teknologi

**Semantic Search dan Hybrid Search pada Korpus Berita Teknologi detikINET**

[![Python](https://img.shields.io/badge/Python-3.10%2B-18181B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Prototipe%20Web-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Model](https://img.shields.io/badge/Model-multilingual--e5--small-6D28D9?style=flat-square)](https://huggingface.co/intfloat/multilingual-e5-small)
[![Korpus](https://img.shields.io/badge/Korpus-103%20Artikel-1D4ED8?style=flat-square)](https://inet.detik.com)
[![Demo Web](https://img.shields.io/badge/Demo%20Web-Online-0D0D0D?style=flat-square)](https://berita-teknologi.streamlit.app)

[Demo](https://berita-teknologi.streamlit.app) · [Ringkasan](#ringkasan) · [Pratinjau Antarmuka](#pratinjau-antarmuka) · [Evaluasi & Grafik](#evaluasi--grafik) · [Struktur Proyek](#struktur-proyek) · [Cara Menjalankan](#cara-menjalankan)

</div>

---

## Ringkasan

Repositori ini berisi **Tugas 3 mata kuliah Temu Kembali Informasi** (Informatika, Universitas Muhammadiyah Malang) oleh Fatimatus Zahroh (NIM ISI-NIM). Proyek ini melanjutkan Tugas 1 (crawling) dan Tugas 2 (TF-IDF dan BM25) pada korpus yang sama, yaitu **103 berita teknologi dari detikINET** yang diambil pada 14 Oktober 2026.

Yang ditambahkan pada Tugas 3:

1. **Semantic Search** dengan Sentence-Transformers, model [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (384 dimensi, awalan `query:` dan `passage:`, vektor dinormalisasi sehingga dot product sama dengan cosine similarity). Artikel dipecah menjadi potongan 80 kata dengan geseran 60 kata (909 potongan), dan skor artikel diambil dari potongan terbaiknya.
2. **Hybrid Search** (pengayaan) yang menggabungkan peringkat BM25 dan Semantic dengan **Reciprocal Rank Fusion** (`k = 60`).
3. **Evaluasi** pada 22 query dengan ground truth yang sama untuk keempat metode (TF-IDF, BM25, Semantic, Hybrid), memakai P@5, R@5, MRR, dan MAP.
4. **Prototipe web Streamlit** dengan tiga halaman: Cari, Cara Kerja, dan Evaluasi.
5. **Notebook Colab** yang bisa dijalankan dari awal sampai akhir.

---

## Pratinjau Antarmuka

### 1. Halaman Cari: pengaturan pencarian dan topik koleksi
<p align="center">
  <img src="assets/ui_cari.png" alt="Halaman Cari berisi banner, pengaturan pencarian, dan kartu topik koleksi" width="100%" />
</p>

### 2. Perbandingan empat metode berdampingan
<p align="center">
  <img src="assets/ui_bandingkan.png" alt="Mode Bandingkan menampilkan Top-5 Semantic, Hybrid RRF, BM25, dan TF-IDF dalam empat kolom" width="100%" />
</p>

### 3. Halaman Evaluasi
<p align="center">
  <img src="assets/ui_evaluasi.png" alt="Halaman Evaluasi menampilkan MAP, MRR, P@5, dan R@5 tiap metode" width="100%" />
</p>

---

## Evaluasi & Grafik

Keempat metode diuji pada koleksi yang sama (**103 artikel**), dengan **22 query**: 14 query leksikal (kata kunci yang tertulis di berita, `Q1-Q14`) dan 8 query parafrase (kalimat dengan kata yang berbeda dari artikel, `Q15-Q22`). Nilai K = 5.

| Metode | P@5 | R@5 | MRR | MAP |
| :--- | ---: | ---: | ---: | ---: |
| **TF-IDF + Cosine** | 0.655 | 0.911 | 0.955 | 0.926 |
| **BM25** (`k1=1.2, b=0.75`) | 0.636 | 0.885 | **1.000** | 0.957 |
| **Semantic** (`e5-small`) | 0.600 | 0.842 | 0.966 | 0.889 |
| **Hybrid** (`RRF k=60`) | **0.664** | **0.923** | **1.000** | **0.969** |

MAP menurut jenis query:

| Metode | Leksikal (14) | Parafrase (8) |
| :--- | ---: | ---: |
| TF-IDF + Cosine | 0.957 | 0.874 |
| BM25 | 0.976 | 0.922 |
| Semantic (`e5-small`) | 0.931 | 0.814 |
| Hybrid (`RRF k=60`) | **0.980** | **0.949** |

### Perbandingan metrik keseluruhan
<p align="center">
  <img src="assets/grafik_perbandingan.png" alt="Perbandingan P@5, R@5, MRR, dan MAP untuk TF-IDF, BM25, Semantic, dan Hybrid, serta MAP menurut jenis query" width="95%" />
</p>

### AP per query dan selisih Semantic dikurangi BM25
<p align="center">
  <img src="assets/grafik_per_query.png" alt="Heatmap AP tiap query untuk empat metode dan diagram batang selisih Semantic dikurangi BM25" width="95%" />
</p>

**Temuan utama:**
- **Hybrid tertinggi secara keseluruhan** (MAP 0.969), tetapi selisihnya dengan BM25 hanya 0.012. Dengan 22 query, selisih sekecil ini belum cukup untuk menyebut Hybrid selalu lebih baik.
- **Semantic sendiri belum mengalahkan BM25**, termasuk pada query parafrase (0.814 vs 0.922). Contohnya `Q16` ("sisa paket data tidak boleh hilang saat masa aktif habis"): BM25 menempatkan empat artikel relevan di lima teratas, Semantic hanya dua (selisih AP 0.69).
- **BM25 dan Semantic saling melengkapi.** Penggabungan keduanya lewat RRF menaikkan MAP query parafrase menjadi 0.949, di atas BM25 (0.922) dan Semantic (0.814).

### Pengaruh pemilihan model embedding

Model pembanding `paraphrase-multilingual-MiniLM-L12-v2` juga diuji pada query dan label yang sama (hasil lengkap ada di folder `output`).

| Model | Metode | MAP | MAP leksikal | MAP parafrase |
| :--- | :--- | ---: | ---: | ---: |
| `multilingual-e5-small` | Semantic | 0.889 | 0.931 | 0.814 |
| `multilingual-e5-small` | Hybrid | 0.969 | 0.980 | 0.949 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Semantic | 0.845 | 0.824 | 0.881 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Hybrid | 0.899 | 0.893 | 0.910 |

e5-small menaikkan MAP Semantic dan Hybrid secara keseluruhan, tetapi MAP Semantic pada query parafrase justru lebih rendah daripada MiniLM. Perbedaan ini berasal dari satu kali run pada 22 query yang sama, jadi belum bisa disimpulkan model mana yang lebih baik secara umum. Aplikasi memakai e5-small.

> **Catatan:** label relevansi query parafrase (`Q15-Q22`) disusun dengan bantuan AI dan belum ditinjau oleh penilai kedua. Kriteria tiap query ada di kolom `kriteria_relevansi` pada `evaluation/queries.csv`.

---

## Struktur Proyek

```text
.
├── app.py                                  # Prototipe Streamlit (halaman Cari, Cara Kerja, Evaluasi)
├── run_semantic.py                         # Embedding dan evaluasi 4 metode (TF-IDF, BM25, Semantic, Hybrid RRF)
├── requirements.txt
├── Tugas3_IR_Semantic_Search_dan_Hybrid_Search.ipynb   # Notebook Colab
├── data/
│   ├── dataset_crawling_ir.csv             # Hasil Tugas 1 (104 baris, 1 duplikat dibuang saat dimuat jadi 103 artikel)
│   └── dataset_preprocessed.csv            # Hasil prapemrosesan untuk TF-IDF dan BM25
├── src/
│   ├── preprocessing.py                    # Case folding, normalisasi, stopword, stemming Sastrawi
│   ├── indexing.py                         # Inverted index (postings, df, panjang dokumen)
│   ├── tfidf_retrieval.py                  # TF-IDF + Cosine (TF = 1 + ln tf, IDF = ln(N/df) + 1)
│   ├── bm25.py                             # BM25 (k1 = 1.2, b = 0.75)
│   ├── boolean_retrieval.py                # Boolean AND, OR, NOT (Tugas 2)
│   ├── semantic.py                         # Encoder multilingual-e5-small, passage 80 kata, cosine search
│   ├── hybrid.py                           # Reciprocal Rank Fusion (k = 60)
│   ├── metrics.py & evaluation.py          # P@K, R@K, MRR, MAP
│   └── search_engine.py                    # Gabungan TF-IDF, BM25, dan Boolean dalam satu kelas
├── evaluation/
│   └── queries.csv                         # 22 query (14 leksikal + 8 parafrase), ground truth, dan kriteria relevansi
├── output/                                 # CSV hasil evaluasi ringkas dan detail per model
├── index/                                  # Cache embedding (dibuat otomatis, tidak ikut repo)
├── assets/                                 # Tangkapan layar dan grafik untuk README
├── .streamlit/config.toml                  # Tema aplikasi
└── .github/                                # Workflow penjaga agar aplikasi tidak tertidur
```

---

## Cara Menjalankan

### Prototipe Web Online
Prototipe dapat dibuka langsung tanpa instalasi di:
**https://berita-teknologi.streamlit.app**

Saat pertama kali dibuka, aplikasi mengunduh model e5-small (sekitar 470 MB), jadi halaman bisa butuh beberapa menit untuk siap.

### Prototipe Web Lokal
Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

Linux atau macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```
Buka **`http://localhost:8501`** di browser.

### Evaluasi dari Terminal
Urutan lengkap dari folder proyek: `pip install -r requirements.txt`, lalu `python run_semantic.py` untuk evaluasi, lalu `python -m streamlit run app.py` untuk prototipe.

```bash
python run_semantic.py                       # e5-small (model utama), hasil di folder output
python run_semantic.py --k 10                # evaluasi untuk K = 10
python run_semantic.py --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
python run_semantic.py --stub                # uji alur tanpa model (bukan untuk laporan)
```

### Notebook Google Colab
Unggah [`Tugas3_IR_Semantic_Search_dan_Hybrid_Search.ipynb`](Tugas3_IR_Semantic_Search_dan_Hybrid_Search.ipynb) ke [Google Colab](https://colab.research.google.com/), pilih **Runtime → Run all**, lalu unggah `dataset_crawling_ir.csv` dan `queries.csv` saat diminta. Notebook menjalankan prapemrosesan, keempat metode, evaluasi, dan dua grafik.

---

## Model & Parameter Utama

- **Model embedding:** `intfloat/multilingual-e5-small` (Hugging Face / Sentence-Transformers), 384 dimensi, panjang konteks maksimum 512 token, awalan asimetris `query: ` untuk query dan `passage: ` untuk artikel, normalisasi L2 (cosine similarity sama dengan dot product).
- **Pemotongan artikel:** potongan 80 kata dengan geseran 60 kata (tumpang tindih 20 kata), judul ikut di setiap potongan. Total 909 potongan. Skor artikel adalah skor potongan terbaiknya (max-pooling).
- **Metode klasik pembanding:** TF-IDF (`1 + ln(tf)`, `ln(N/df) + 1`) dengan cosine similarity, serta BM25 (`k1 = 1.2`, `b = 0.75`). Prapemrosesan memakai Sastrawi.
- **Pengayaan (Hybrid Search):** Reciprocal Rank Fusion menggabungkan peringkat lengkap BM25 dan Semantic dengan konstanta `k = 60`:

  $$\text{RRF}(d) = \sum_{i \in \{\text{BM25}, \text{Semantic}\}} \frac{1}{60 + \text{rank}_i(d)}$$

- **Evaluasi:** K = 5 untuk semua metode, dengan P@5, R@5, MRR, dan MAP dihitung dari peringkat lengkap seluruh dokumen.
- **Versi pustaka (run Colab):** sentence-transformers 5.7.0, torch 2.14.1 (CPU), Sastrawi 1.0.1, numpy 2.4.6, pandas 2.2.3.

---

## Catatan Metodologis

- Semantic Search menghitung **kedekatan vektor (cosine similarity)** dalam ruang embedding, bukan memahami makna seperti manusia.
- Skor tiap metode berbeda skala, jadi hasil dibandingkan lewat urutannya, bukan angkanya.
- Dataset asli Tugas 1 tidak pernah ditimpa. Satu baris ganda (D104 sama dengan D4) hanya dikeluarkan saat dimuat, sehingga koleksi menjadi 103 artikel.
- Hak cipta artikel tetap milik detikINET, dan data hanya dipakai untuk tugas kuliah.
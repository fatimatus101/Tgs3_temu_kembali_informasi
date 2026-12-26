# Tugas 3 – Modern IR: Semantic Search (Temu Kembali Informasi)

Semantic Search (Sentence-Transformers) dibandingkan dengan TF-IDF + cosine dan BM25 dari Tugas 2,
ditambah pengayaan Hybrid Search (Reciprocal Rank Fusion). Koleksi: 103 artikel detikINET (Tugas 1).

## Instalasi
```bash
pip install -r requirements.txt
```

## Cara menjalankan (dari folder tugas3_ir)
```bash
python run_semantic.py                 # embedding + evaluasi 4 metode (unduh model saat pertama kali)
python -m streamlit run app.py         # prototipe pencarian di browser (http://localhost:8501)
```
Tanpa internet: `python run_semantic.py --stub` hanya menguji alur dengan embedding pengganti;
hasilnya BUKAN hasil semantic dan tidak boleh dipakai di laporan.

Model lain (contoh e5): `python run_semantic.py --model intfloat/multilingual-e5-small --qp "query: " --pp "passage: "`

## Struktur
- `src/` : modul Tugas 2 (preprocessing, index, TF-IDF, BM25) + `semantic.py`, `hybrid.py`, `metrics.py`
- `evaluation/queries.csv` : 22 query (14 leksikal, 8 parafrase) + ground truth
- `data/` : dataset hasil Tugas 1 dan hasil prapemrosesan
- `output/` : hasil evaluasi; `index/` : cache embedding
- `Tugas3_IR_SemanticSearch.ipynb` : notebook mandiri untuk Colab

## Contoh query
`ponsel yang layarnya bisa dilipat`, `sisa paket data tidak boleh hilang saat masa aktif habis`,
`komponen memori makin mahal`, `telkomsel 5g`

"""Prototipe Semantic Search Berita Teknologi """
import os, sys, re, html
from collections import Counter
from time import perf_counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import pandas as pd
import streamlit as st
from search_engine import SearchEngine
from preprocessing import preprocess_text
from semantic import SemanticRetriever, STEmbedder, StubEmbedder, DEFAULT_MODEL
from hybrid import rrf
from metrics import evaluate, summarize, load_queries

st.set_page_config(page_title="Temu · Berita Teknologi", layout="wide",
                   initial_sidebar_state="collapsed")
USE_STUB = os.environ.get("USE_STUB") == "1"      # hanya untuk menguji tampilan tanpa model
RRF_K = 60

# ------------------------------------------------------------------ ikon (SVG, gaya garis)
ICONS = {
    "phone": '<rect width="14" height="20" x="5" y="2" rx="2"/><path d="M12 18h.01"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "wifi": '<path d="M12 20h.01"/><path d="M2 8.82a15 15 0 0 1 20 0"/><path d="M5 12.86a10 10 0 0 1 14 0"/>'
            '<path d="M8.5 16.43a5 5 0 0 1 7 0"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 '
              '4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "watch": '<circle cx="12" cy="12" r="6"/><path d="M12 10v2l1 1"/><path d="m16.13 7.66-.81-4.05a2 2 0 0 0-2-1.61h-2.68a2 2 0 0 0-2 1.61l-.78 4.05"/>'
             '<path d="m7.88 16.36.8 4a2 2 0 0 0 2 1.64h2.7a2 2 0 0 0 2-1.64l.8-4"/>',
    "bot": '<path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/><path d="M2 14h2M20 14h2M15 13v2M9 13v2"/>',
    "laptop": '<path d="M20 16V7a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v9m16 0H4m16 0 1.28 2.55a1 1 0 0 1-.9 1.45H3.62a1 1 0 0 1-.9-1.45L4 16"/>',
    "news": '<path d="M4 22h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16a2 2 0 0 1-2 2Zm0 0a2 2 0 0 1-2-2v-9c0-1.1.9-2 2-2h2"/>'
            '<path d="M18 14h-8M15 18h-5M10 6h8v4h-8V6Z"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "sparkles": '<path d="M9.94 15.5A2 2 0 0 0 8.5 14.06l-6.14-1.58a.5.5 0 0 1 0-.96L8.5 9.94A2 2 0 0 0 9.94 8.5l1.58-6.14a.5.5 0 0 1 .96 0L14.06 8.5a2 2 0 0 0 1.44 1.44l6.14 1.58a.5.5 0 0 1 0 .96L15.5 14.06a2 2 0 0 0-1.44 1.44l-1.58 6.14a.5.5 0 0 1-.96 0z"/>',
}


def ico(name, size=22, sw=1.8):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


# kategori topik (dekoratif): ikon dan warna kartu ditentukan dari kata kunci pada judul
KATEGORI = [
    ("AI & Chatbot", ("ai", "kecerdasan buatan", "chatgpt", "gemini", "openai", "copilot", "llm", "robot", "deepseek"),
     "bot", "#EDE9FE", "#6D28D9"),
    ("Keamanan Siber", ("keamanan", "penipuan", "peretas", "hacker", "siber", "malware", "phishing", "ransomware",
                        "scam", "kebocoran", "serangan"), "shield", "#FEE2E2", "#B91C1C"),
    ("Ponsel & Gadget", ("ponsel", "hp", "iphone", "samsung", "android", "smartphone", "lipat", "oppo", "vivo",
                         "xiaomi", "pixel", "galaxy", "realme", "ipad"), "phone", "#DBEAFE", "#1D4ED8"),
    ("Jaringan & Internet", ("internet", "5g", "jaringan", "telkomsel", "indosat", "xl", "wifi", "wi-fi", "starlink",
                             "satelit", "kuota", "sinyal", "fiber", "operator", "komdigi"), "wifi", "#CFFAFE", "#0E7490"),
    ("Wearable", ("jam pintar", "smartwatch", "gelang", "wearable", "watch", "band"), "watch", "#FCE7F3", "#BE185D"),
    ("Chip & Memori", ("chip", "memori", "ram", "prosesor", "nvidia", "gpu", "cpu", "ssd", "semikonduktor",
                       "snapdragon"), "cpu", "#FEF3C7", "#B45309"),
    ("Laptop & PC", ("laptop", "komputer", "pc", "macbook", "windows", "mac"), "laptop", "#DCFCE7", "#15803D"),
]
_URUT = ["AI & Chatbot", "Keamanan Siber", "Wearable", "Jaringan & Internet", "Ponsel & Gadget", "Chip & Memori", "Laptop & PC"]
KATEGORI.sort(key=lambda x: _URUT.index(x[0]))   # urutan prioritas pencocokan kata kunci
KAT_UMUM = ("Teknologi Umum", (), "news", "#F1F5F9", "#475569")


def kategori(title):
    t = str(title).lower()
    for kat in KATEGORI:
        if any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", t) for k in kat[1]):
            return kat
    return KAT_UMUM


# ------------------------------------------------------------------ gaya
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Plus Jakarta Sans', sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1240px; padding: 1rem 2rem 2rem 2rem; }
@media (max-width: 700px) { .block-container { padding: 1rem .8rem 2rem .8rem; } }

/* ---------- navbar ---------- */
.st-key-nav { background: transparent; border: none; border-bottom: 1px solid #DCE3EE; border-radius: 0;
              padding: .2rem 0 .9rem 0; margin-bottom: 1.2rem; box-shadow: none; }
.st-key-nav [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-nav a[data-testid="stPageLink-NavLink"] { justify-content: center; border-radius: 999px; padding: .55rem 1.1rem;
        text-decoration: none; background: transparent; }
.st-key-nav a[data-testid="stPageLink-NavLink"] p { color: #3B4A66 !important; font-weight: 600 !important; margin: 0; }
.st-key-nav a[data-testid="stPageLink-NavLink"]:hover { background: #FFF1E6; }
.st-key-nav [class*="st-key-navon_"] a[data-testid="stPageLink-NavLink"] { background: #0F2A47; }
.st-key-nav [class*="st-key-navon_"] a[data-testid="stPageLink-NavLink"] p { color: #fff !important; }
.brand { display: flex; align-items: center; gap: .7rem; }
.brand-mark { width: 44px; height: 44px; border-radius: 14px; background: linear-gradient(135deg, #0F2A47, #1E5A8C);
              color: #fff; display: grid; place-items: center; }
.brand-name { font-weight: 800; font-size: 1.3rem; color: #0F2A47; line-height: 1; letter-spacing: -.02em; }
.brand-name b { color: #F97316; }
.brand-sub { font-size: .68rem; letter-spacing: .14em; color: #7B88A1; font-weight: 700; margin-top: 4px; }

/* ---------- hero ---------- */
.st-key-hero { position: relative; overflow: hidden; border-radius: 28px; padding: 2.2rem 2.6rem 2.2rem 2.6rem;
        color: #fff; background-color: #0A1F38;
        background-image: radial-gradient(1000px 400px at 90% -10%, #1F6FA8 0%, rgba(31,111,168,0) 60%),
                          radial-gradient(rgba(255,255,255,.10) 1px, transparent 1px),
                          linear-gradient(135deg, #0A1F38 0%, #0F2F52 60%, #0E3B5F 100%);
        background-size: auto, 22px 22px, auto; }
.eyebrow { display: inline-flex; align-items: center; gap: .55rem; font-size: .72rem; font-weight: 800;
           letter-spacing: .14em; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.18);
           border-radius: 999px; padding: .4rem 1rem; }
.eyebrow i { width: 9px; height: 9px; border-radius: 50%; background: #FBBF24; display: inline-block; }
.st-key-hero [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-hero [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] { margin-top: .9rem; }
.st-key-hero h1 { font-size: 2.45rem; line-height: 1.18; font-weight: 800; margin: 1rem 0 .7rem 0; padding: 0; color: #fff;
           letter-spacing: -.02em; }
.st-key-hero h1 em { color: #FBBF24; font-style: italic; }
[data-testid="stHeaderActionElements"] { display: none !important; }
.hdesc { color: rgba(255,255,255,.78); max-width: 560px; margin: 0 0 1.1rem 0; font-size: .98rem; line-height: 1.6; }
.st-key-hb1 a[data-testid="stPageLink-NavLink"], .st-key-hb2 a[data-testid="stPageLink-NavLink"] {
        justify-content: center; border-radius: 10px; padding: .7rem 1rem; text-decoration: none; }
.st-key-hb1 a[data-testid="stPageLink-NavLink"] { background: #F97316; box-shadow: 0 8px 20px rgba(249,115,22,.35); }
.st-key-hb2 a[data-testid="stPageLink-NavLink"] { background: #fff; }
.st-key-hb1 a[data-testid="stPageLink-NavLink"] *, .st-key-hb1 a[data-testid="stPageLink-NavLink"] p { color: #fff !important; font-weight: 700 !important; margin: 0; }
.st-key-hb2 a[data-testid="stPageLink-NavLink"] *, .st-key-hb2 a[data-testid="stPageLink-NavLink"] p { color: #0F2A47 !important; font-weight: 700 !important; margin: 0; }
.st-key-hb1 a:hover { filter: brightness(1.08); }
.st-key-hb2 a:hover { background: #FFF4EA !important; }
.hpill { display: inline-flex; align-items: center; gap: .5rem; background: #fff; color: #0F2A47; font-weight: 700;
         font-size: .85rem; border-radius: 999px; padding: .5rem 1rem; margin: 0 .5rem .4rem 0; }
.hpill i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.art { position: relative; width: 330px; height: 250px; flex: 0 0 330px; }
.art .orbit { position: absolute; inset: 24px 34px; border: 1.5px dashed rgba(255,255,255,.28); border-radius: 50%; }
.art .core { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); width: 112px; height: 112px;
             border-radius: 32px; background: linear-gradient(135deg, #F97316, #FDBA74); color: #fff;
             display: grid; place-items: center; box-shadow: 0 0 70px rgba(249,115,22,.55); }
.art .bub { position: absolute; width: 54px; height: 54px; border-radius: 17px; display: grid; place-items: center;
            background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.3); color: #fff;
            backdrop-filter: blur(6px); animation: fl 5s ease-in-out infinite; }
.b1 { left: 14px; top: 16px; color: #67E8F9 !important; }
.b2 { right: 20px; top: 4px; animation-delay: -1.2s !important; color: #FDE68A !important; }
.b3 { left: -4px; bottom: 46px; animation-delay: -2.1s !important; color: #FDA4AF !important; }
.b4 { right: -4px; bottom: 40px; animation-delay: -3s !important; color: #C4B5FD !important; }
.b5 { left: 96px; bottom: -6px; animation-delay: -.6s !important; color: #86EFAC !important; }
.b6 { right: 104px; top: -8px; animation-delay: -3.8s !important; }
@keyframes fl { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-9px); } }
@media (max-width: 900px) { .art { display: none; } .st-key-hero h1 { font-size: 1.8rem; } }

/* ---------- kartu pencarian ---------- */
.st-key-kartu { background: #fff; border: 1px solid #DCE3EE; border-radius: 18px; padding: 1.3rem 1.6rem 1.2rem 1.6rem; }
.lab { font-size: .72rem; font-weight: 800; letter-spacing: .14em; color: #7B88A1; }
.stTextInput input { border-radius: 14px; padding: .8rem 1rem; font-size: 1rem; background: #FBFCFE; border: 1px solid #DDE3EF; }
.stTextInput input:focus { border-color: #F97316; box-shadow: 0 0 0 3px rgba(249,115,22,.15); }
div.stButton > button { border-radius: 999px; font-weight: 700; }
div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #F97316, #FB7B3C); border: none; color: #fff;
        padding: .7rem 1.2rem; box-shadow: 0 8px 20px rgba(249,115,22,.32); }
div.stButton > button[kind="secondary"] { background: #F5F7FC; border: 1px solid #DDE3EF; color: #27344F;
        font-weight: 600; font-size: .8rem; padding: .25rem .9rem; }
div.stButton > button[kind="secondary"]:hover { border-color: #F97316; color: #C2410C; background: #FFF4EA; }
[data-testid="stButtonGroup"] button[data-variant="pills"] { border-radius: 999px; padding: .4rem 1.1rem; font-weight: 600;
        border: 1px solid #DDE3EE; background: #F5F7FC; }
[data-testid="stButtonGroup"] button[data-variant="pills"]:hover { border-color: #F97316; }
[data-testid="stButtonGroup"] button[data-variant="pills"][data-selected="true"] { background: #F97316; border-color: #F97316;
        box-shadow: 0 6px 16px rgba(249,115,22,.3); }
[data-testid="stButtonGroup"] button[data-variant="pills"][data-selected="true"] * { color: #fff !important; }
.st-key-nav [class*="st-key-navon_"] a[data-testid="stPageLink-NavLink"] span { color: #fff !important; }
.lab { position: relative; top: -9px; }

.lab2 { font-size: .8rem; font-weight: 700; color: #3B4A66; margin: .5rem 0 .35rem 0; }
.stTextInput input { padding-left: 2.8rem !important; font-size: 1.05rem !important; background-color: #fff !important;
        background-repeat: no-repeat; background-position: 1rem center; background-size: 20px;
        background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F97316' stroke-width='2.2' stroke-linecap='round'><circle cx='11' cy='11' r='8'/><path d='m21 21-4.3-4.3'/></svg>"); }
div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #0F2A47, #1E5A8C) !important;
        box-shadow: 0 8px 20px rgba(15,42,71,.28) !important; }
div.stButton > button[kind="tertiary"] { color: #3B4A66; font-size: .8rem; font-weight: 600; padding: .2rem .4rem;
        justify-content: flex-start; }
div.stButton > button[kind="tertiary"]:hover { color: #EA580C; background: #FFF4EA; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] { font-weight: 600; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] { background: #fff; color: #EA580C;
        box-shadow: 0 2px 8px rgba(15,27,51,.14); }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] * { color: #EA580C !important; }
[data-testid="stPopover"] button { border-radius: 12px; height: 2.6rem; }

/* ---------- hasil ---------- */
.rh { font-size: .95rem; color: #3B4A66; margin: 1.2rem 0 .7rem 0; }
.rh b { color: #0F2A47; }
.card { display: flex; gap: 1rem; background: #fff; border: 1px solid #E5E9F2; border-radius: 18px; padding: 1rem 1.2rem;
        margin-bottom: .75rem; box-shadow: 0 1px 3px rgba(15,27,51,.04); transition: all .15s; }
.card:hover { border-color: #FDBA74; box-shadow: 0 10px 26px rgba(249,115,22,.12); transform: translateY(-1px); }
.tile { position: relative; flex: 0 0 52px; height: 52px; border-radius: 16px; display: grid; place-items: center; }
.tile .rk { position: absolute; top: -7px; left: -7px; min-width: 22px; height: 22px; padding: 0 5px; border-radius: 999px;
            background: #0F2A47; color: #fff; font-size: .72rem; font-weight: 800; display: grid; place-items: center;
            border: 2px solid #fff; }
.card.top .tile .rk { background: #F97316; }
.body { flex: 1; min-width: 0; }
.card a.title { font-weight: 700; font-size: 1.03rem; color: #0F1B33 !important; text-decoration: none !important; line-height: 1.35; }
.card a.title:hover { color: #EA580C; }
.meta { margin: .45rem 0 .5rem 0; display: flex; gap: .5rem; flex-wrap: wrap; align-items: center; }
.chip { font-size: .72rem; font-weight: 700; border-radius: 999px; padding: .12rem .7rem; background: #F1F5F9; color: #3B4A66; }
.chip.sc { background: #ECFDF5; color: #047857; }
.bar { height: 6px; width: 130px; background: #EEF2F8; border-radius: 999px; overflow: hidden; }
.bar > div { height: 100%; background: linear-gradient(90deg, #F97316, #FBBF24); border-radius: 999px; }
.why-l { font-size: .7rem; font-weight: 800; letter-spacing: .08em; color: #8794AD; text-transform: uppercase; }
.why { font-size: .9rem; color: #3B4A66; line-height: 1.55; margin-top: 2px; }
.note { background: #FFF7E6; border: 1px solid #FDE2A8; color: #7A4B06; border-radius: 14px; padding: .7rem 1rem;
        font-size: .85rem; margin-top: .6rem; }
.colhead { color: #fff; font-weight: 800; border-radius: 12px; padding: .55rem .9rem; margin-bottom: .6rem; font-size: .92rem; }
.mini { display: flex; gap: .6rem; background: #fff; border: 1px solid #E5E9F2; border-radius: 14px; padding: .6rem .7rem;
        margin-bottom: .5rem; font-size: .83rem; line-height: 1.35; }
.mini.rel { border-color: #34D399; background: #F0FDF8; }
.mini .t2 { flex: 0 0 34px; height: 34px; border-radius: 11px; display: grid; place-items: center; }
.mini b { color: #0F2A47; }
.mini .sc2 { color: #7B88A1; font-size: .72rem; }
.mini .sh { display: inline-block; background: #FFEDD5; color: #C2410C; font-weight: 800; font-size: .66rem;
            border-radius: 999px; padding: 0 .5rem; margin-left: .3rem; }

/* ---------- beranda / info ---------- */
.sec { font-size: 1.15rem; font-weight: 800; color: #0F2A47; margin: 1.6rem 0 .7rem 0; }
.grid6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: .8rem; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; }
@media (max-width: 1000px) { .grid6 { grid-template-columns: repeat(3, 1fr); } .grid4 { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 600px) { .grid6, .grid4, .grid3 { grid-template-columns: repeat(2, 1fr); } }
.topic { text-align: center; }
[class*="st-key-tp_"] { background: #fff; border: 1px solid #E5E9F2; border-radius: 18px; padding: 1rem 1rem .8rem 1rem; transition: all .15s; }
[class*="st-key-tp_"]:hover { border-color: #FDBA74; box-shadow: 0 10px 26px rgba(249,115,22,.12); }
[class*="st-key-tp_"] div.stButton > button { font-size: .8rem; }
.topic .ic { width: 52px; height: 52px; border-radius: 16px; display: grid; place-items: center; margin: 0 auto .6rem auto; }
.topic b { display: block; font-size: .88rem; color: #0F2A47; }
.topic span { font-size: .76rem; color: #7B88A1; }
.icard { background: #fff; border: 1px solid #E5E9F2; border-radius: 18px; padding: 1.1rem 1.2rem; height: 100%; }
.icard .no { width: 34px; height: 34px; border-radius: 11px; background: #FFF1E6; color: #EA580C; font-weight: 800;
             display: grid; place-items: center; margin-bottom: .6rem; }
.icard h4 { margin: 0 0 .3rem 0; color: #0F2A47; font-size: 1rem; }
.icard p { margin: 0; color: #55637A; font-size: .88rem; line-height: 1.55; }
.icard code { font-size: .8rem; }
.mtile { background: #fff; border: 1px solid #E5E9F2; border-radius: 18px; padding: 1rem 1.2rem; }
.mtile.best { border: 2px solid #F97316; background: #FFFAF5; }
.mtile .mn { font-weight: 800; color: #0F2A47; font-size: .95rem; }
.mtile .mv { font-size: 2rem; font-weight: 800; color: #EA580C; line-height: 1.2; }
.mtile .ms { font-size: .78rem; color: #55637A; }
.mtile .bd { display: inline-block; background: #F97316; color: #fff; font-size: .66rem; font-weight: 800; border-radius: 999px;
             padding: 0 .55rem; margin-left: .4rem; vertical-align: middle; }
.foot { margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid #E5E9F2; font-size: .82rem; color: #7B88A1; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & model
@st.cache_resource(show_spinner="Memuat data dan model embedding (pertama kali bisa beberapa menit)...")
def load():
    engine = SearchEngine.from_preprocessed("data/dataset_preprocessed.csv")
    emb = StubEmbedder() if USE_STUB else STEmbedder(DEFAULT_MODEL)
    tag = "stub" if USE_STUB else DEFAULT_MODEL.split("/")[-1]
    sem = SemanticRetriever(engine.df.reset_index(drop=True), emb, chunk=True,
                            cache_path=f"index/emb_{tag}_chunk.npz")
    return engine, sem, tag


# ------------------------------------------------------------------ navigasi atas
PAGES = [("cari", "Cari", ":material/search:"), ("kerja", "Cara Kerja", ":material/account_tree:"),
         ("eval", "Evaluasi", ":material/bar_chart:")]


def halaman_cari():
    render_cari()


def halaman_kerja():
    render_kerja()


def halaman_eval():
    render_eval()


PAGE = {"cari": st.Page(halaman_cari, title="Cari", url_path="cari", default=True),
        "kerja": st.Page(halaman_kerja, title="Cara Kerja", url_path="cara-kerja"),
        "eval": st.Page(halaman_eval, title="Evaluasi", url_path="evaluasi")}
nav = st.navigation(list(PAGE.values()), position="hidden")

with st.container(key="nav"):
    cols = st.columns([4.2, 1, 1.25, 1.1], vertical_alignment="center")
    cols[0].markdown(
        f'<div class="brand"><div class="brand-mark">{ico("search", 24, 2.2)}</div><div>'
        '<div class="brand-name">temu<b>teknologi</b></div>'
        '<div class="brand-sub">TKI · TUGAS 3 · MODERN IR</div></div></div>', unsafe_allow_html=True)
    for c, (key, label, icon) in zip(cols[1:], PAGES):
        with c.container(key=("navon_" if nav.title == PAGE[key].title else "navoff_") + key):
            st.page_link(PAGE[key], label=label, icon=icon, width="stretch")

engine, sem, TAG = load()
all_ids = engine.df["doc_id"].tolist()
KAT = {r.doc_id: kategori(r.title) for r in engine.df.itertuples()}
N_DOC = len(all_ids)

# ------------------------------------------------------------------ fungsi pencarian
LABEL = {"Semantic": "Semantic", "Hybrid RRF": "Hybrid (RRF)", "BM25": "BM25", "TF-IDF": "TF-IDF + Cosine",
         "Bandingkan semua metode": "Bandingkan"}
MODES4 = ["Semantic", "Hybrid (RRF)", "BM25", "TF-IDF + Cosine"]
WARNA = {"Semantic": "#6D28D9", "Hybrid (RRF)": "#EA580C", "BM25": "#0F766E", "TF-IDF + Cosine": "#1D4ED8"}
CONTOH = ["ponsel yang layarnya bisa dilipat",
          "tarif langganan internet di rumah dianggap terlalu mahal",
          "modus penipuan online yang mengelabui korban",
          "kecerdasan buatan dimanfaatkan penjahat untuk menyerang komputer",
          "komponen memori makin mahal"]


def bm25_rank(q):
    t = preprocess_text(q)
    r = [d for d, _ in engine.bm25.search(t, len(all_ids))]
    seen = set(r)
    return r + [d for d in all_ids if d not in seen]


def jalankan(query, mode, k):
    """Kembalikan list (doc_id, skor, penjelasan, label_penjelasan)."""
    items = []
    if mode == "Semantic":
        for r in sem.search(query, k):
            items.append((r["doc_id"], r["score"], r["passage"], "Bagian yang paling mirip dengan query"))
    elif mode == "Hybrid (RRF)":
        b = bm25_rank(query)
        s = [d for d, _ in sem.rank_all(query)]
        for d, sc in rrf([b, s], RRF_K)[:k]:
            items.append((d, sc, f"Peringkat BM25: {b.index(d) + 1} · Peringkat Semantic: {s.index(d) + 1}",
                          "Asal skor gabungan (RRF)"))
    else:
        method = "bm25" if mode == "BM25" else "tfidf"
        for r in engine.search(query, method, k):
            items.append((r["doc_id"], r["score"], r["snippet"], "Cuplikan di sekitar kata yang cocok"))
    return items


def tile_html(d, size=52, rank=None, cls="tile", ik=22):
    _, ikon, bg, fg = KAT[d][0], KAT[d][2], KAT[d][3], KAT[d][4]
    badge = f'<span class="rk">{rank}</span>' if rank else ""
    return (f'<div class="{cls}" style="background:{bg};color:{fg}">{ico(ikon, ik)}{badge}</div>')


def kartu(rank, d, score, why, why_label, top_score):
    row = engine.df.loc[d]
    pct = 0 if top_score <= 0 else max(0.0, min(100.0, 100 * score / top_score))
    return (f'<div class="card {"top" if rank == 1 else ""}">{tile_html(d, rank=rank)}'
            f'<div class="body"><a class="title" href="{html.escape(str(row.url))}" target="_blank">'
            f'{html.escape(str(row.title))}</a>'
            f'<div class="meta"><span class="chip">{d}</span><span class="chip">{html.escape(KAT[d][0])}</span>'
            f'<span class="chip sc">skor {score:.4f}</span>'
            f'<div class="bar" title="skor relatif terhadap peringkat 1"><div style="width:{pct:.0f}%"></div></div></div>'
            f'<div class="why-l">{html.escape(why_label)}</div>'
            f'<div class="why">{html.escape(str(why))}</div></div></div>')


def mini(rank, d, score, shared=0, rel=None):
    judul = html.escape(str(engine.df.loc[d, "title"]))
    badge = f'<span class="sh">{shared}/4 metode</span>' if shared >= 2 else ""
    _, _, bg, fg = KAT[d][0], KAT[d][2], KAT[d][3], KAT[d][4]
    t2 = f'<div class="t2" style="background:{bg};color:{fg}">{ico(KAT[d][2], 18)}</div>'
    cls = "mini rel" if rel else "mini"
    tanda = " ✓" if rel else ""
    return (f'<div class="{cls}">{t2}<div><b>{rank}.</b> {judul}{badge}<br>'
            f'<span class="sc2">{d}{tanda} · skor {score:.4f}</span></div></div>')


def pilih_topik(nama):
    st.session_state["topik"] = nama


def kartu_topik(d, nomor):
    row = engine.df.loc[d]
    cuplikan = re.sub(r"\s+", " ", str(row.content)).strip()[:230]
    return (f'<div class="card">{tile_html(d, rank=nomor)}'
            f'<div class="body"><a class="title" href="{html.escape(str(row.url))}" target="_blank">'
            f'{html.escape(str(row.title))}</a>'
            f'<div class="meta"><span class="chip">{d}</span><span class="chip">{html.escape(KAT[d][0])}</span></div>'
            f'<div class="why">{html.escape(cuplikan)}...</div></div></div>')


def tampil_topik(nama):
    ids = sorted((d for d, v in KAT.items() if v[0] == nama), key=lambda x: int(x[1:]))
    st.button("Kembali ke semua topik", icon=":material/arrow_back:", type="tertiary",
              on_click=pilih_topik, args=(None,))
    st.markdown(f'<div class="rh"><b>{len(ids)} artikel</b> pada topik <b>{html.escape(nama)}</b></div>',
                unsafe_allow_html=True)
    st.markdown("".join(kartu_topik(d, i) for i, d in enumerate(ids, 1)), unsafe_allow_html=True)


def grid_topik():
    hitung = Counter(v[0] for v in KAT.values())
    daftar = [kat for kat in KATEGORI + [KAT_UMUM] if hitung.get(kat[0])]
    for awal in range(0, len(daftar), 4):
        kolom = st.columns(4)
        for j, (col, (nama, _, ikon, bg, fg)) in enumerate(zip(kolom, daftar[awal:awal + 4])):
            idx = awal + j
            with col.container(key=f"tp_{idx}"):
                st.markdown(f'<div class="topic"><div class="ic" style="background:{bg};color:{fg}">{ico(ikon, 26)}</div>'
                            f'<b>{nama}</b><span>{hitung[nama]} artikel</span></div>', unsafe_allow_html=True)
                st.button(f"Lihat {hitung[nama]} artikel", key=f"btn_tp_{idx}", width="stretch",
                          on_click=pilih_topik, args=(nama,))


# ------------------------------------------------------------------ halaman: CARI
def render_cari():
    with st.container(key="hero"):
        kiri, kanan = st.columns([1.7, 1], vertical_alignment="center")
        with kiri:
            st.markdown("""<span class="eyebrow"><i></i>MODERN INFORMATION RETRIEVAL</span>
<h1>Pencarian <em> berita</em> teknologi</h1>
<p class="hdesc">Tulis kata kunci atau kalimat biasa, lalu bandingkan cara kerja pencarian berbasis kata (BM25, TF-IDF) dengan pencarian berbasis vektor (Semantic) dan gabungannya (Hybrid RRF).</p>
<span class="hpill"><i style="background:#7C3AED"></i>Semantic</span><span class="hpill"><i style="background:#F97316"></i>Hybrid RRF</span><span class="hpill"><i style="background:#0F766E"></i>BM25</span><span class="hpill"><i style="background:#2563EB"></i>TF-IDF</span>""",
                        unsafe_allow_html=True)
            t1, t2, _ = st.columns([1, 1, 1.6])
            with t1.container(key="hb1"):
                st.page_link(PAGE["kerja"], label="Cara kerja", icon=":material/account_tree:", width="stretch")
            with t2.container(key="hb2"):
                st.page_link(PAGE["eval"], label="Evaluasi", icon=":material/bar_chart:", width="stretch")
        with kanan:
            st.markdown(f"""<div class="art"><div class="orbit"></div><div class="core">{ico("cpu", 58, 1.6)}</div>
<div class="bub b1">{ico("phone", 26)}</div><div class="bub b2">{ico("bot", 26)}</div><div class="bub b3">{ico("shield", 26)}</div>
<div class="bub b4">{ico("watch", 26)}</div><div class="bub b5">{ico("wifi", 26)}</div><div class="bub b6">{ico("laptop", 26)}</div></div>""",
                        unsafe_allow_html=True)

    st.markdown('<div class="sec">Pengaturan pencarian</div>', unsafe_allow_html=True)
    with st.container(key="kartu"):
        c1, c2, c3 = st.columns([3, 2.2, 2.2], gap="large")
        with c1:
            query = st.text_input("Kata kunci atau pertanyaan", key="q", placeholder="Tanya apa saja soal berita teknologi...")
            st.button("Cari", type="primary", icon=":material/arrow_forward:", icon_position="right", width="stretch")
        with c2:
            pilih = st.radio("Cara mencari", list(LABEL), key="metode")
        with c3:
            kk = st.select_slider("Jumlah hasil (K)", options=[5, 10, 15], value=5, key="jumlah")
            with st.popover("Parameter sistem", icon=":material/tune:", width="stretch"):
                st.caption(f"Model: `{sem.embedder.model_name}`")
                st.caption(f"Potongan teks: 80 kata, stride 60 ({len(sem.passages)} potongan)")
                st.caption(f"BM25: k1={getattr(engine.bm25, 'k1', 1.2)}, b={getattr(engine.bm25, 'b', 0.75)}")
                st.caption(f"RRF: k={RRF_K}")

    mode = LABEL.get(pilih, "Semantic")
    k = int(kk)

    if not (query or "").strip():
        topik = st.session_state.get("topik")
        if topik:
            tampil_topik(topik)
        else:
            st.markdown('<div class="sec">Topik dalam koleksi</div>', unsafe_allow_html=True)
            grid_topik()
        return

    mulai = perf_counter()
    if mode == "Bandingkan":
        hasil = {m: jalankan(query, m, k) for m in MODES4}
        ms = (perf_counter() - mulai) * 1000
        bersama = Counter(d for h in hasil.values() for d, *_ in h)
        semua4 = sum(1 for v in bersama.values() if v == 4)
        st.markdown(f'<div class="rh">Top-{k} dari keempat metode untuk “<b>{html.escape(query)}</b>” · {ms:.0f} ms · '
                    f'<b>{semua4}</b> artikel muncul di keempat metode</div>', unsafe_allow_html=True)
        kolom = st.columns(4)
        for col, m in zip(kolom, MODES4):
            with col:
                st.markdown(f'<div class="colhead" style="background:{WARNA[m]}">{m}</div>', unsafe_allow_html=True)
                if not hasil[m]:
                    st.caption("Tidak ada dokumen yang memuat kata query.")
                st.markdown("".join(mini(i, d, sc, bersama[d]) for i, (d, sc, _, _) in enumerate(hasil[m], 1)),
                            unsafe_allow_html=True)
        return

    items = jalankan(query, mode, k)
    ms = (perf_counter() - mulai) * 1000
    if not items:
        st.warning("Tidak ditemukan dokumen yang memuat kata pada query ini. Metode berbasis kata hanya menemukan "
                   "dokumen yang memuat kata query; coba metode Semantic atau Hybrid.")
        return
    st.markdown(f'<div class="rh"><b>{len(items)} hasil</b> untuk “{html.escape(query)}” · metode <b>{mode}</b> · '
                f'{ms:.0f} ms</div>', unsafe_allow_html=True)
    top = items[0][1]
    st.markdown("".join(kartu(i, d, sc, why, lab, top) for i, (d, sc, why, lab) in enumerate(items, 1)),
                unsafe_allow_html=True)
    st.markdown('<div class="note">Skor tiap metode berbeda skala sehingga angkanya tidak bisa dibandingkan langsung; '
                'bandingkan <b>urutannya</b>. Sistem ini menghitung kedekatan vektor, bukan memahami makna seperti manusia.</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman: CARA KERJA
def render_kerja():
    st.markdown('<div class="sec" style="margin-top:.6rem">Alur sistem</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="grid4">'
        '<div class="icard"><div class="no">1</div><h4>Prapemrosesan</h4><p>Case folding, pembersihan, stopword, dan stemming '
        'Sastrawi untuk metode berbasis kata. Embedding memakai teks asli.</p></div>'
        '<div class="icard"><div class="no">2</div><h4>Indeks &amp; skor kata</h4><p>Inverted index menghitung TF-IDF + cosine '
        'dan BM25 (k1=1,2; b=0,75) seperti pada Tugas 2.</p></div>'
        f'<div class="icard"><div class="no">3</div><h4>Embedding</h4><p>Artikel dipecah menjadi potongan ±80 kata (stride 60) '
        f'agar tiap potongan muat dan fokus pada satu topik. Skor artikel = potongan terbaiknya. Total {len(sem.passages)} potongan.</p></div>'
        f'<div class="icard"><div class="no">4</div><h4>Hybrid RRF</h4><p>Peringkat BM25 dan Semantic digabung dengan '
        f'<code>Σ 1/({RRF_K}+peringkat)</code>, lalu diurutkan ulang.</p></div></div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Contoh perhitungan RRF</div>', unsafe_allow_html=True)
    st.text_input("Query contoh", value="ponsel yang layarnya bisa dilipat", key="q_cara")
    contoh = st.session_state.get("q_cara") or "ponsel yang layarnya bisa dilipat"
    b = bm25_rank(contoh)
    s = [d for d, _ in sem.rank_all(contoh)]
    baris = []
    for d, sc in rrf([b, s], RRF_K)[:5]:
        rb, rs = b.index(d) + 1, s.index(d) + 1
        baris.append({"Dokumen": d, "Judul": engine.df.loc[d, "title"], "Peringkat BM25": rb,
                      "Peringkat Semantic": rs, f"1/({RRF_K}+BM25)": round(1 / (RRF_K + rb), 5),
                      f"1/({RRF_K}+Semantic)": round(1 / (RRF_K + rs), 5), "Skor RRF": round(sc, 5)})
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
    st.caption("Peringkat dihitung dari urutan LENGKAP seluruh dokumen, bukan hanya Top-k.")

    st.markdown('<div class="sec">Yang perlu diingat</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="grid3">'
        '<div class="icard"><h4>Bukan pemahaman manusia</h4><p>Sistem menghitung kedekatan vektor. Dua teks yang dekat di ruang vektor '
        'belum tentu bermakna sama bagi manusia.</p></div>'
        '<div class="icard"><h4>Tidak selalu lebih baik</h4><p>Semantic dapat menemukan artikel tanpa kata yang sama, tetapi BM25 sering '
        'lebih tepat untuk kata kunci spesifik. Lihat halaman Evaluasi untuk angkanya.</p></div>'
        f'<div class="icard"><h4>Model &amp; parameter</h4><p><code>{html.escape(sem.embedder.model_name)}</code><br>'
        f'Vektor dinormalisasi sehingga dot product = cosine similarity.</p></div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman: EVALUASI
@st.cache_data(show_spinner="Menghitung evaluasi seluruh query...")
def hitung_evaluasi(k, tag):
    Q = load_queries("evaluation/queries.csv")
    R = {"TF-IDF": {}, "BM25": {}, "Semantic": {}, "Hybrid (BM25+Semantic)": {}}
    for q in Q.itertuples():
        t = preprocess_text(q.query)
        for nama, ret in (("TF-IDF", engine.tfidf), ("BM25", engine.bm25)):
            r = [d for d, _ in ret.search(t, len(all_ids))]
            seen = set(r)
            R[nama][q.query_id] = r + [d for d in all_ids if d not in seen]
        R["Semantic"][q.query_id] = [d for d, _ in sem.rank_all(q.query)]
        R["Hybrid (BM25+Semantic)"][q.query_id] = [d for d, _ in rrf([R["BM25"][q.query_id], R["Semantic"][q.query_id]], RRF_K)]
    return evaluate(R, Q, k), R, Q


def render_eval():
    if not os.path.exists("evaluation/queries.csv"):
        st.error("File evaluation/queries.csv tidak ditemukan.")
        return
    if USE_STUB:
        st.warning("Mode uji (stub): angka di halaman ini BUKAN hasil model semantik asli.")
    st.markdown('<div class="sec" style="margin-top:.6rem">Perbandingan metode</div>', unsafe_allow_html=True)
    kp = st.pills("K", [5, 10], default=5, key="k_eval", format_func=lambda x: f"K = {x}",
                  label_visibility="collapsed")
    k = kp or 5
    det, R, Q = hitung_evaluasi(k, TAG)
    ring = summarize(det, k)
    terbaik = ring["MAP"].idxmax()
    st.markdown(f'<div class="rh">{len(Q)} query · koleksi {N_DOC} artikel · query dan ground truth sama untuk semua metode</div>',
                unsafe_allow_html=True)
    tiles = []
    for m in ring.index:
        r = ring.loc[m]
        tiles.append(f'<div class="mtile {"best" if m == terbaik else ""}"><div class="mn">{html.escape(m)}'
                     f'{"<span class=bd>MAP tertinggi</span>" if m == terbaik else ""}</div>'
                     f'<div class="mv">{r["MAP"]:.3f}</div><div class="ms">MAP · MRR {r["MRR"]:.3f} · '
                     f'P@{k} {r[f"P@{k}"]:.3f} · R@{k} {r[f"R@{k}"]:.3f}</div></div>')
    st.markdown('<div class="grid4">' + "".join(tiles) + "</div>", unsafe_allow_html=True)
    st.bar_chart(ring[[f"P@{k}", f"R@{k}", "MRR", "MAP"]].T, height=320, stack=False, color=["#6D28D9", "#EA580C", "#0F766E", "#1D4ED8"][:len(ring)])

    st.markdown('<div class="sec">Menurut jenis query</div>', unsafe_allow_html=True)
    tabs = st.tabs(["Semua query"] + [f"{t.capitalize()} ({(Q.tipe == t).sum()})" for t in sorted(Q.tipe.unique())])
    for tab, sub in zip(tabs, [det] + [det[det.tipe == t] for t in sorted(Q.tipe.unique())]):
        with tab:
            st.dataframe(summarize(sub, k).style.highlight_max(axis=0, color="#FFEDD5").format("{:.3f}"),
                         width="stretch")

    st.markdown('<div class="sec">Lihat per query</div>', unsafe_allow_html=True)
    qid = st.selectbox("Query", Q.query_id.tolist(), format_func=lambda x: f"{x} · {Q.set_index('query_id').loc[x, 'query']}")
    q = Q[Q.query_id == qid].iloc[0]
    st.markdown(f'<div class="note"><b>{qid}</b> · tipe <b>{q.tipe}</b> · relevan: {", ".join(sorted(q.relevant))}<br>'
                f'{html.escape(str(q.kriteria_relevansi))}</div>', unsafe_allow_html=True)
    kol = st.columns(len(R))
    for col, (m, per_q) in zip(kol, R.items()):
        with col:
            ap_q = det[(det.metode == m) & (det.query_id == qid)]["AP"].iloc[0]
            st.markdown(f'<div class="colhead" style="background:#0F2A47">{html.escape(m)} · AP {ap_q:.2f}</div>',
                        unsafe_allow_html=True)
            st.markdown("".join(mini(i, d, 0.0, 0, d in q.relevant).replace(" · skor 0.0000", "")
                                for i, d in enumerate(per_q[qid][:k], 1)), unsafe_allow_html=True)
    st.caption("Kotak hijau bertanda ✓ = artikel relevan menurut ground truth.")
    st.download_button("Unduh detail evaluasi (CSV)", det.to_csv(index=False).encode("utf-8"),
                       file_name=f"evaluasi_detail_K{k}.csv", mime="text/csv")


# ------------------------------------------------------------------ jalankan halaman + footer
nav.run()
st.markdown('<div class="foot">Tugas 3 Temu Kembali Informasi.  </div>', unsafe_allow_html=True)
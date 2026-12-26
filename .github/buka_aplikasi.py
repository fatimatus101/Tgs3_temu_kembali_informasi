"""Buka aplikasi Streamlit supaya tidak tidur. Dijalankan terjadwal oleh workflows/jaga-aktif.yml.

Streamlit Community Cloud menidurkan aplikasi yang 12 jam tidak dikunjungi. Permintaan HTTP biasa
tidak menjalankan aplikasinya, jadi halaman dibuka dengan browser sampai isinya tampil.
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

# GANTI dengan alamat aplikasimu setelah di-deploy ke Streamlit Community Cloud.
URL = os.environ.get("APP_URL", "https://GANTI-DENGAN-NAMA-APPMU.streamlit.app/")
JUDUL = "Temu Berita Teknologi"  # teks heading di app.py; dipakai sebagai tanda aplikasi sudah tampil
BATAS = 12 * 60  # detik; server yang baru bangun perlu mengunduh model

with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.environ.get("BROWSER", "chrome"))
    page = browser.new_page()
    page.goto(URL, timeout=120_000)
    mulai, aktif = time.time(), False
    while not aktif and time.time() - mulai < BATAS:
        tombol = page.get_by_role("button", name="get this app back up")
        if tombol.count():
            print("Aplikasi tidur, dibangunkan.", flush=True)
            tombol.first.click()
        page.wait_for_timeout(5000)
        aktif = any(frame.get_by_role("heading", name=JUDUL).count()
                    for frame in page.frames)
    print(f"{'Aplikasi aktif' if aktif else 'Aplikasi tidak terbuka'} setelah {time.time() - mulai:.0f} detik.")
    browser.close()
sys.exit(not aktif)
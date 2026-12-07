"""
Klasifikasi Teks Pembelajaran Mendalam — IndoBERT
Aplikasi deployment untuk penelitian:
"Analisis Pembelajaran Mendalam Melalui Klasifikasi Teks Buku Bahasa Indonesia
 Berbasis Bidirectional Encoder Representations from Transformers (BERT)"

Pascalifran Hendrawan — 065121171 — Ilmu Komputer FMIPA Universitas Pakuan

Menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import os
import re
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi dasar
# ----------------------------------------------------------------------------

APP_TITLE = "Klasifikasi Teks Buku"
DEFAULT_MODEL_DIR = "model_indobert"
BASE_MODEL_ID = "indobenchmark/indobert-base-p1"

# Urutan label harus SAMA PERSIS dengan saat pelatihan di Colab.
# Mengacu pada tahap Labeling Data (Gambar 8 proposal):
#   0 = Berkesadaran, 1 = Bermakna, 2 = Menyenangkan
LABELS = ["Berkesadaran", "Bermakna", "Menyenangkan"]

# Warna kategori — slot 1-3 palet kategorikal (lolos uji keterbacaan buta warna).
LABEL_COLORS = {
    "Berkesadaran": "#2a78d6",   # biru
    "Bermakna": "#eb6834",       # oranye
    "Menyenangkan": "#1baf7a",   # aqua
}

# Deskripsi singkat tiap indikator — ubah agar sesuai rumusan di proposal Anda.
LABEL_DESKRIPSI = {
    "Berkesadaran": "Peserta didik menyadari tujuan, proses, dan nilai dari kegiatan belajar yang dijalani.",
    "Bermakna": "Pembelajaran terhubung dengan pengalaman dan konteks kehidupan sehingga memberi pelajaran yang berarti.",
    "Menyenangkan": "Suasana belajar menggembirakan dan mendorong keterlibatan aktif peserta didik.",
}

# Ramp sekuensial satu warna (biru → navy) untuk confusion matrix.
SEQ_BLUE = ["#eaf1fb", "#c6d9f2", "#9dbde6", "#6f9bd6", "#3f75bd", "#1f4f8f", "#0b2545"]

st.set_page_config(page_title=APP_TITLE, page_icon="📘", layout="wide")


# ----------------------------------------------------------------------------
# Tampilan (CSS)
# ----------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap');

:root {
  --navy: #0b2545;
  --navy-2: #13315c;
  --navy-3: #1d4478;
  --gold: #b08d57;
  --ink: #1b2430;
  --muted: #5b6675;
  --line: #dde2ea;
  --bg: #f4f6f9;
  --card: #ffffff;
  --shadow: 0 1px 2px rgba(11, 37, 69, .05), 0 4px 14px rgba(11, 37, 69, .05);
}

.stApp, .stMarkdown, .stApp p, .stApp label, .stApp button, .stApp input,
.stApp textarea, .stApp [data-baseweb] {
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }

/* ---------- Banner utama ---------- */
.hero {
  position: relative; overflow: hidden;
  background:
    radial-gradient(600px 240px at 92% -10%, rgba(176,141,87,.28), transparent 70%),
    radial-gradient(500px 300px at 0% 120%, rgba(61,120,200,.30), transparent 70%),
    linear-gradient(135deg, var(--navy) 0%, var(--navy-2) 55%, var(--navy-3) 100%);
  border-radius: 18px; padding: 2.4rem 2.6rem 2.2rem; color: #fff;
  border-bottom: 4px solid var(--gold);
  box-shadow: 0 10px 30px rgba(11, 37, 69, .18);
  margin-bottom: 1rem;
}
.hero-eyebrow {
  font-size: .72rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase;
  color: #d8bd8c; margin-bottom: .7rem;
}
.hero-title {
  font-family: 'Source Serif 4', Georgia, serif; font-weight: 600;
  font-size: 2.15rem; line-height: 1.2; margin: 0 0 .7rem; color: #fff;
}
.hero-sub { max-width: 66ch; font-size: .98rem; line-height: 1.65; color: rgba(255,255,255,.82); margin: 0 0 1.3rem; }
.hero-tags { display: flex; flex-wrap: wrap; gap: .5rem; }
.tag {
  font-size: .75rem; font-weight: 500; padding: .32rem .8rem; border-radius: 999px;
  border: 1px solid rgba(255,255,255,.28); background: rgba(255,255,255,.08); color: #fff;
}

/* ---------- Status model ---------- */
.status {
  display: inline-flex; align-items: center; gap: .55rem; font-size: .82rem; font-weight: 500;
  padding: .45rem .95rem; border-radius: 999px; background: #fff; border: 1px solid var(--line);
  color: var(--ink); box-shadow: var(--shadow); margin: .2rem 0 1.1rem;
}
.status .dot { width: 9px; height: 9px; border-radius: 50%; background: #1baf7a; box-shadow: 0 0 0 4px rgba(27,175,122,.18); }

/* ---------- Kartu indikator ---------- */
.indikator { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: .2rem 0 1.4rem; }
.ind-kartu {
  background: var(--card); border: 1px solid var(--line); border-top: 4px solid var(--aksen);
  border-radius: 12px; padding: 1rem 1.15rem 1.1rem; box-shadow: var(--shadow);
}
.ind-nomor { font-size: .68rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.ind-nama { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.2rem; font-weight: 600; color: var(--navy); margin: .2rem 0 .35rem; }
.ind-isi { font-size: .82rem; line-height: 1.55; color: var(--muted); }
@media (max-width: 800px) { .indikator { grid-template-columns: 1fr; } .hero { padding: 1.6rem 1.3rem; } .hero-title { font-size: 1.6rem; } }

/* ---------- Judul seksi ---------- */
.seksi { margin: .2rem 0 .9rem; padding-bottom: .6rem; border-bottom: 1px solid var(--line); }
.seksi-judul { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.3rem; font-weight: 600; color: var(--navy); }
.seksi-ket { font-size: .86rem; color: var(--muted); margin-top: .2rem; line-height: 1.55; }

/* ---------- Kartu hasil ---------- */
.hasil {
  background: var(--card); border: 1px solid var(--line); border-left: 6px solid var(--aksen);
  border-radius: 12px; padding: 1.2rem 1.4rem; box-shadow: var(--shadow); margin-bottom: 1rem;
}
.hasil-label { font-size: .7rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.hasil-nama {
  font-family: 'Source Serif 4', Georgia, serif; font-size: clamp(1.25rem, 2.1vw, 1.85rem); font-weight: 600;
  color: var(--aksen); margin: .15rem 0 .3rem; overflow-wrap: normal; word-break: normal;
}
.hasil-isi { font-size: .84rem; color: var(--muted); line-height: 1.55; margin-bottom: .9rem; }
.hasil-baris { display: flex; justify-content: space-between; align-items: baseline; font-size: .84rem; color: var(--muted); margin-bottom: .35rem; }
.hasil-baris b { font-size: 1.1rem; color: var(--navy); font-weight: 700; }
.meter { height: 8px; border-radius: 999px; background: #e9edf3; overflow: hidden; }
.meter i { display: block; height: 100%; border-radius: 999px; background: var(--aksen); }

.kosong {
  border: 1.5px dashed #c5cdd9; border-radius: 12px; padding: 2.4rem 1.4rem; text-align: center;
  color: var(--muted); font-size: .9rem; background: rgba(255,255,255,.6);
}
.kosong b { color: var(--navy); }

/* ---------- Komponen Streamlit ---------- */
[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: .9rem 1.1rem; box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .78rem; font-weight: 600; letter-spacing: .04em; }
[data-testid="stMetricValue"] { color: var(--navy); font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: .75rem 1.15rem; font-weight: 600; color: var(--muted); }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: var(--navy); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--navy); height: 3px; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

.stButton > button, .stDownloadButton > button {
  border-radius: 9px; font-weight: 600; padding: .55rem 1.1rem; border: 1px solid var(--line);
  transition: transform .06s ease, box-shadow .15s ease, background .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { box-shadow: 0 4px 12px rgba(11,37,69,.14); }
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(1px); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: var(--navy); border-color: var(--navy); color: #fff;
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover { background: var(--navy-3); border-color: var(--navy-3); color: #fff; }

section[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: .7rem; padding: .3rem 0 .9rem; border-bottom: 1px solid var(--line); margin-bottom: 1rem; }
.brand-logo {
  width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, var(--navy), var(--navy-3)); color: #fff; font-weight: 700; font-size: .95rem;
  border-bottom: 3px solid var(--gold);
}
.brand-nama { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; color: var(--navy); font-size: 1.05rem; line-height: 1.2; }
.brand-sub { font-size: .72rem; color: var(--muted); }
.panel-judul { font-size: .7rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-bottom: .5rem; }

[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stAlert"] pre, [data-testid="stAlert"] code { color: var(--ink); background: rgba(255,255,255,.65); }
[data-testid="stFileUploader"] section { border-radius: 12px; border: 1.5px dashed #c5cdd9; background: #fff; }
[data-testid="stExpander"] { border-radius: 10px; background: #fff; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border-radius: 10px; }
[data-testid="stVegaLiteChart"], .stVegaLiteChart { background: transparent; }

/* ---------- Footer ---------- */
.footer {
  margin-top: 2.6rem; padding: 1.4rem 1.6rem; border-radius: 14px; background: #fff;
  border: 1px solid var(--line); border-top: 3px solid var(--gold); box-shadow: var(--shadow);
  display: flex; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap; align-items: flex-end;
}
.footer-nama { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.05rem; font-weight: 600; color: var(--navy); }
.footer-meta { font-size: .82rem; color: var(--muted); line-height: 1.6; }
.footer-judul { font-size: .78rem; color: var(--muted); max-width: 52ch; line-height: 1.55; font-style: italic; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def judul_seksi(judul: str, keterangan: str = "") -> None:
    ket = f'<div class="seksi-ket">{keterangan}</div>' if keterangan else ""
    st.markdown(
        f'<div class="seksi"><div class="seksi-judul">{judul}</div>{ket}</div>',
        unsafe_allow_html=True,
    )


def kartu_hasil(kategori: str, skor: float) -> str:
    return (
        f'<div class="hasil" style="--aksen:{LABEL_COLORS[kategori]}">'
        f'<div class="hasil-label">Kategori hasil klasifikasi</div>'
        f'<div class="hasil-nama">{kategori}</div>'
        f'<div class="hasil-isi">{LABEL_DESKRIPSI[kategori]}</div>'
        f'<div class="hasil-baris"><span>Tingkat keyakinan</span><b>{skor:.2%}</b></div>'
        f'<div class="meter"><i style="width:{skor * 100:.1f}%"></i></div>'
        f"</div>"
    )


def gaya_grafik(chart):
    """Samakan tipografi dan hilangkan bingkai bawaan pada semua grafik."""
    return (
        chart.configure_view(stroke=None)
        .configure_axis(labelFont="Inter", titleFont="Inter", titleColor="#5b6675",
                        labelColor="#5b6675")
        .configure_legend(labelFont="Inter", titleFont="Inter", titleColor="#5b6675",
                          labelColor="#5b6675")
    )


# ----------------------------------------------------------------------------
# Preprocessing — WAJIB identik dengan preprocessing saat training
# ----------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Cleaning + case folding, sama seperti tahap Data Preparation."""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------------------------------------------------------
# Pemuatan model
# ----------------------------------------------------------------------------

def folder_model_valid(lokasi: str) -> bool:
    """Folder model yang sah harus punya config.json. Folder kosong tidak dihitung."""
    return os.path.isfile(os.path.join(lokasi, "config.json"))


def cari_folder_model(model_path: str) -> str:
    """
    Tentukan lokasi folder model secara pasti.

    Dua jebakan yang ditangani di sini:

    1. `streamlit run` memakai folder tempat perintah diketik sebagai acuan,
       bukan folder tempat app.py berada. Path relatif seperti "model_indobert"
       bisa menunjuk ke tempat yang salah.
    2. Folder bernama benar tapi KOSONG (misalnya sisa ekstraksi zip) tetap
       lolos pemeriksaan os.path.isdir, lalu Transformers gagal dengan pesan
       "Couldn't instantiate the backend tokenizer…" yang menyesatkan — seolah
       masalah tokenizer, padahal hanya foldernya yang kosong.

    Karena itu folder dianggap sah hanya jika berisi config.json, dan
    pencarian dilanjutkan ke lokasi lain bila belum ketemu.
    """
    if os.path.isabs(model_path):
        return model_path

    folder_app = os.path.dirname(os.path.abspath(__file__))
    nama = os.path.basename(model_path.rstrip("/\\")) or model_path

    kandidat = [
        model_path,                                   # relatif ke folder kerja
        os.path.join(folder_app, model_path),         # di sebelah app.py
    ]

    # Satu tingkat ke bawah, dari folder kerja maupun dari folder app.py.
    for induk in (os.getcwd(), folder_app):
        try:
            for anak in sorted(os.listdir(induk)):
                jalur = os.path.join(induk, anak)
                if os.path.isdir(jalur):
                    kandidat.append(os.path.join(jalur, nama))
        except OSError:
            pass

    for lokasi in kandidat:
        if folder_model_valid(lokasi):
            return lokasi

    return model_path


def diagnosa(model_path: str) -> str:
    """Keterangan teknis yang ditampilkan saat model gagal dimuat."""
    baris = []
    try:
        import transformers
        baris.append(f"Transformers : {transformers.__version__}")
    except Exception:
        baris.append("Transformers : tidak terpasang")
    try:
        import tokenizers
        baris.append(f"Tokenizers   : {tokenizers.__version__}")
    except Exception:
        baris.append("Tokenizers   : tidak terpasang")

    lokasi = cari_folder_model(model_path)
    baris.append(f"Folder dicari: {os.path.abspath(lokasi)}")
    baris.append(f"Folder kerja : {os.getcwd()}")

    if os.path.isdir(lokasi):
        isi = sorted(os.listdir(lokasi))
        baris.append(f"Isi folder   : {', '.join(isi) if isi else '(kosong)'}")
        baris.append(f"vocab.txt    : {'ADA' if 'vocab.txt' in isi else 'TIDAK ADA'}")
    else:
        baris.append("Isi folder   : folder tidak ditemukan")

    return "\n".join(baris)


def muat_tokenizer(model_path: str):
    """
    Muat tokenizer, dengan jalur cadangan.

    Model yang dilatih di Google Colab menyimpan `tokenizer.json` dalam format
    serialisasi versi terbaru. Kalau versi Transformers di komputer ini lebih
    lama, berkas itu gagal dibaca dan muncul:

        ValueError: Couldn't instantiate the backend tokenizer from one of: …

    Padahal IndoBERT memakai WordPiece, yang seluruh kosakatanya juga tersimpan
    di `vocab.txt`. Jadi kalau jalur utama gagal, tokenizer dibangun ulang dari
    `vocab.txt` — hasil tokenisasinya identik, tanpa perlu memutakhirkan pustaka.
    """
    from transformers import AutoTokenizer

    lokasi = cari_folder_model(model_path)

    try:
        return AutoTokenizer.from_pretrained(lokasi)
    except Exception as kegagalan_utama:
        berkas_vocab = os.path.join(lokasi, "vocab.txt")
        if not os.path.exists(berkas_vocab):
            raise RuntimeError(
                f"{type(kegagalan_utama).__name__}: {kegagalan_utama}\n\n"
                f"vocab.txt tidak ditemukan, jadi jalur cadangan tidak bisa dipakai."
            ) from kegagalan_utama

        from transformers import BertTokenizerFast

        return BertTokenizerFast(
            berkas_vocab,
            do_lower_case=True,
            tokenize_chinese_chars=True,
            strip_accents=None,
        )


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    """Muat tokenizer + model sekali saja, lalu disimpan di cache."""
    import torch
    from transformers import AutoModelForSequenceClassification

    tokenizer = muat_tokenizer(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(cari_folder_model(model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(texts, tokenizer, model, device, max_length: int = 128, batch_size: int = 32):
    """Klasifikasi sekumpulan teks. Mengembalikan array probabilitas (n_teks, n_kelas)."""
    import torch

    cleaned = [clean_text(t) for t in texts]
    probs_all = []

    for i in range(0, len(cleaned), batch_size):
        chunk = cleaned[i : i + batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        probs_all.append(probs)

    return np.vstack(probs_all)


# ----------------------------------------------------------------------------
# Komponen grafik
# ----------------------------------------------------------------------------

def chart_probabilities(probs_row: np.ndarray) -> alt.Chart:
    """Bar horizontal skor keyakinan per kategori, dengan label nilai langsung."""
    df = pd.DataFrame({"Kategori": LABELS, "Skor": probs_row})

    base = alt.Chart(df).encode(
        y=alt.Y("Kategori:N", sort=LABELS, title=None,
                axis=alt.Axis(labelFontSize=13, domain=False, ticks=False)),
        x=alt.X("Skor:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", grid=True, gridColor="#e6e9ef",
                              domain=False, ticks=False, labelColor="#898781")),
    )

    bars = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        color=alt.Color(
            "Kategori:N",
            scale=alt.Scale(domain=LABELS, range=[LABEL_COLORS[c] for c in LABELS]),
            legend=None,  # identitas sudah dibawa label sumbu-y, bukan warna saja
        ),
        tooltip=[alt.Tooltip("Kategori:N"), alt.Tooltip("Skor:Q", format=".2%")],
    )

    # Label nilai langsung — relief rule: nilai tetap terbaca tanpa mengandalkan warna.
    labels = base.mark_text(align="left", dx=6, fontSize=12, color="#52514e").encode(
        text=alt.Text("Skor:Q", format=".1%")
    )

    return gaya_grafik((bars + labels).properties(height=120))


def chart_confusion_matrix(cm: np.ndarray) -> alt.Chart:
    """Heatmap confusion matrix — satu hue, terang ke gelap."""
    rows = []
    for i, aktual in enumerate(LABELS):
        for j, prediksi in enumerate(LABELS):
            rows.append({"Aktual": aktual, "Prediksi": prediksi, "Jumlah": int(cm[i, j])})
    df = pd.DataFrame(rows)
    vmax = max(int(cm.max()), 1)

    heat = alt.Chart(df).mark_rect(stroke="#ffffff", strokeWidth=3, cornerRadius=4).encode(
        # labelOverlap=False: ketiga nama kelas wajib tampil, jangan ada yang
        # disembunyikan otomatis saat kolom menyempit.
        x=alt.X("Prediksi:N", sort=LABELS, title="Kelas hasil klasifikasi",
                axis=alt.Axis(labelAngle=0, labelFontSize=11, labelOverlap=False,
                              labelPadding=6, domain=False, ticks=False)),
        y=alt.Y("Aktual:N", sort=LABELS, title="Kelas aktual",
                axis=alt.Axis(labelFontSize=11, labelOverlap=False,
                              domain=False, ticks=False)),
        color=alt.Color("Jumlah:Q",
                        scale=alt.Scale(range=SEQ_BLUE, domain=[0, vmax]),
                        legend=alt.Legend(title="Jumlah data")),
        tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
    )

    # Angka ditulis di setiap sel: makna tidak pernah dibawa warna saja.
    text = alt.Chart(df).mark_text(fontSize=15, fontWeight="bold").encode(
        x=alt.X("Prediksi:N", sort=LABELS),
        y=alt.Y("Aktual:N", sort=LABELS),
        text=alt.Text("Jumlah:Q"),
        color=alt.condition(
            alt.datum.Jumlah > vmax * 0.55,
            alt.value("#ffffff"),
            alt.value("#0b0b0b"),
        ),
    )

    return gaya_grafik((heat + text).properties(height=280))


# ----------------------------------------------------------------------------
# Ekstraksi teks dari PDF
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def jumlah_halaman_pdf(data: bytes) -> int:
    """Hitung jumlah halaman saja — tanpa membaca teksnya, jadi cepat."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return len(pdf.pages)


@st.cache_data(show_spinner=False)
def ekstrak_pdf(data: bytes, hal_awal: int, hal_akhir: int) -> pd.DataFrame:
    """
    Ambil teks HANYA dari rentang halaman yang diminta.

    Buku pelajaran penuh gambar dan bisa puluhan megabita. Membaca seluruh
    halaman sekaligus memakan waktu belasan menit, padahal biasanya hanya
    sebagian bab yang dianalisis. Karena itu yang dibaca hanya rentang yang
    dipilih, dan memori tiap halaman dilepas setelah selesai (`flush_cache`)
    supaya pemakaian RAM tidak menumpuk.
    """
    import pdfplumber

    baris = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        total = len(pdf.pages)
        hal_akhir = min(hal_akhir, total)
        penanda = st.progress(0.0, text="Membaca halaman…")
        jumlah = max(hal_akhir - hal_awal + 1, 1)

        for urutan, nomor in enumerate(range(hal_awal, hal_akhir + 1), start=1):
            halaman = pdf.pages[nomor - 1]
            baris.append({"halaman": nomor, "teks_halaman": halaman.extract_text() or ""})
            halaman.flush_cache()
            penanda.progress(urutan / jumlah, text=f"Membaca halaman {nomor} dari {hal_akhir}…")

        penanda.empty()

    return pd.DataFrame(baris)


def rapikan_paragraf(teks: str) -> str:
    """
    Susun ulang baris hasil ekstraksi PDF menjadi paragraf.

    Ekstraksi PDF memberi satu baris per baris cetak, tanpa baris kosong antar
    paragraf. Penanda akhir paragraf yang dipakai di sini: baris yang jauh lebih
    pendek dari lebar baris normal halaman — itu baris terakhir sebuah paragraf
    (atau sebuah judul). Paragraf dipisahkan dengan baris kosong.
    """
    # "anak-\nanak" -> "anak-anak" (reduplikasi Bahasa Indonesia)
    teks = re.sub(r"-\n\s*", "-", teks)

    baris = [b.strip() for b in teks.split("\n")]
    baris = [re.sub(r"[ \t]+", " ", b) for b in baris if b.strip()]
    if not baris:
        return ""

    panjang = sorted(len(b) for b in baris)
    lebar_normal = panjang[len(panjang) // 2] or 1  # median lebar baris

    paragraf, sedang_disusun = [], []
    for b in baris:
        sedang_disusun.append(b)
        if len(b) < 0.80 * lebar_normal:  # baris pendek = paragraf selesai
            paragraf.append(" ".join(sedang_disusun))
            sedang_disusun = []
    if sedang_disusun:
        paragraf.append(" ".join(sedang_disusun))

    return "\n\n".join(paragraf)


def pecah_teks(teks: str, mode: str) -> list[str]:
    """Pecah teks halaman menjadi kalimat atau paragraf."""
    teks = rapikan_paragraf(teks)
    if mode == "Per paragraf":
        potongan = [p.strip() for p in teks.split("\n\n")]
    else:
        potongan = []
        for paragraf in teks.split("\n\n"):
            # pisah setelah . ! ? yang diikuti spasi + huruf kapital/kutip
            potongan += re.split(r"(?<=[.!?])\s+(?=[\"'(A-Z])", paragraf)
    return [p.strip() for p in potongan if p.strip()]


def layak_diklasifikasi(teks: str, min_kata: int) -> bool:
    """Saring nomor halaman, judul pendek, dan potongan yang bukan kalimat."""
    if len(teks.split()) < min_kata:
        return False
    huruf = sum(c.isalpha() for c in teks)
    return huruf >= 0.5 * len(teks)  # buang baris yang didominasi angka/simbol


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">IB</div>'
        '<div><div class="brand-nama">IndoBERT Classifier</div>'
        '<div class="brand-sub">Analisis Pembelajaran Mendalam</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="panel-judul">Pengaturan model</div>', unsafe_allow_html=True)

    # Satu kolom saja: nama folder dipakai apa adanya, dan bila kebetulan berisi
    # repo id Hugging Face (berbentuk "pemilik/nama-model"), Transformers akan
    # mengurusnya sendiri tanpa perlu saklar tambahan.
    model_path = st.text_input("Folder model", value=DEFAULT_MODEL_DIR)
    st.caption(
        "Folder harus berisi `config.json`, `model.safetensors`, "
        "`tokenizer.json`/`vocab.txt`."
    )

    max_length = st.slider("Max length token", 32, 256, 128, step=32,
                           help="Harus sama dengan nilai saat training (proposal: 128).")

    muat = st.button("Muat / muat ulang model", width="stretch")
    if muat:
        load_model.clear()

    st.divider()
    st.markdown('<div class="panel-judul">Informasi</div>', unsafe_allow_html=True)
    st.caption(
        f"**Model dasar**  \n`{BASE_MODEL_ID}`  \n\n"
        f"**Kelas**  \n{', '.join(LABELS)}"
    )


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

st.markdown(
    '<div class="hero">'
    '<div class="hero-eyebrow">Penelitian Skripsi · Ilmu Komputer</div>'
    '<div class="hero-title">Klasifikasi Teks Buku Bahasa Indonesia<br>Berbasis IndoBERT</div>'
    '<p class="hero-sub">Mengklasifikasikan teks Buku Bahasa Indonesia Kelas V ke dalam tiga '
    "indikator pembelajaran mendalam menggunakan model IndoBERT hasil fine-tuning.</p>"
    '<div class="hero-tags">'
    '<span class="tag">IndoBERT</span>'
    '<span class="tag">Fine-tuning</span>'
    '<span class="tag">3 kelas indikator</span>'
    f'<span class="tag">Max length {max_length} token</span>'
    "</div></div>",
    unsafe_allow_html=True,
)

# Muat model
tokenizer = model = device = None
if not str(model_path).strip():
    st.info("**Isi nama folder model di sidebar** — biasanya `model_indobert`.")
else:
    try:
        with st.spinner("Memuat model IndoBERT…"):
            tokenizer, model, device = load_model(model_path)
        st.markdown(
            f'<div class="status"><span class="dot"></span>'
            f"Model siap digunakan · Perangkat: <b>{str(device).upper()}</b></div>",
            unsafe_allow_html=True,
        )
    except Exception as e:  # noqa: BLE001
        st.error(
            f"**Model belum bisa dimuat.**\n\n```\n{type(e).__name__}: {e}\n```\n\n"
            "Pastikan folder model hasil training sudah tersedia. Lihat `README.md` "
            "untuk cara menyimpan model dari Google Colab.",
        )
        with st.expander("Keterangan teknis (tunjukkan ini bila meminta bantuan)"):
            st.code(diagnosa(model_path), language=None)

n_label_model = getattr(getattr(model, "config", None), "num_labels", None)
if model is not None and n_label_model != len(LABELS):
    st.warning(
        f"Model memiliki **{n_label_model}** kelas, sedangkan aplikasi mengharapkan "
        f"**{len(LABELS)}** ({', '.join(LABELS)}). Periksa kembali urutan label saat training.",
    )

# Kartu penjelasan tiga indikator
st.markdown(
    '<div class="indikator">'
    + "".join(
        f'<div class="ind-kartu" style="--aksen:{LABEL_COLORS[lab]}">'
        f'<div class="ind-nomor">Indikator {i}</div>'
        f'<div class="ind-nama">{lab}</div>'
        f'<div class="ind-isi">{LABEL_DESKRIPSI[lab]}</div></div>'
        for i, lab in enumerate(LABELS, start=1)
    )
    + "</div>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["Klasifikasi Teks", "Klasifikasi Massal", "Evaluasi Model"]
)


# ----------------------------------------------------------------------------
# Tab 1 — klasifikasi satu teks
# ----------------------------------------------------------------------------

with tab1:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        judul_seksi("Masukkan teks", "Ketik, tempel, atau pilih contoh kalimat dari buku.")

        contoh = {
            "— pilih contoh —": "",
            "Contoh: berkesadaran": "Aku sadar bahwa kegiatan bersih kelas membantu menjaga sikap peduli terhadap lingkungan dan teman.",
            "Contoh: bermakna": "Kegiatan belajar tentang membaca cerita membuat pengalamanku di kelas terasa bermakna dan memberi pelajaran baik.",
            "Contoh: menyenangkan": "Kegiatan membuat prakarya dari barang bekas bersama teman membuat suasana belajar menjadi sangat menyenangkan.",
        }
        pilihan = st.selectbox("Contoh teks", list(contoh.keys()), label_visibility="collapsed")

        teks = st.text_area(
            "Teks",
            value=contoh[pilihan],
            height=170,
            placeholder="Ketik atau tempel kalimat dari Buku Bahasa Indonesia di sini…",
            label_visibility="collapsed",
        )

        klik = st.button("Klasifikasikan", type="primary", width="stretch",
                         disabled=(model is None))

    with col_out:
        judul_seksi("Hasil klasifikasi", "Kategori terprediksi beserta sebaran skor keyakinannya.")

        if klik:
            if not teks.strip():
                st.info("Teks masih kosong.")
            else:
                t0 = time.perf_counter()
                probs = predict([teks], tokenizer, model, device, max_length)[0]
                durasi = (time.perf_counter() - t0) * 1000

                idx = int(np.argmax(probs))
                kategori = LABELS[idx]
                skor = float(probs[idx])

                st.markdown(kartu_hasil(kategori, skor), unsafe_allow_html=True)
                st.altair_chart(chart_probabilities(probs), width="stretch")

                if skor < 0.60:
                    st.warning(
                        "Keyakinan model di bawah 60% — teks ini berada di wilayah "
                        "abu-abu antar kategori dan sebaiknya diperiksa manual.",
                    )

                with st.expander("Detail pemrosesan"):
                    st.write("**Teks setelah preprocessing**")
                    st.code(clean_text(teks) or "(kosong)", language=None)
                    tok = tokenizer.tokenize(clean_text(teks))
                    st.write(f"**Jumlah token:** {len(tok) + 2} (termasuk `[CLS]` dan `[SEP]`)")
                    st.code(" ".join(["[CLS]"] + tok + ["[SEP]"]), language=None)
                    st.caption(f"Waktu inferensi: {durasi:.0f} ms")
        else:
            st.markdown(
                '<div class="kosong">Masukkan teks di sebelah kiri, lalu tekan '
                "<b>Klasifikasikan</b> untuk melihat hasilnya.</div>",
                unsafe_allow_html=True,
            )


# ----------------------------------------------------------------------------
# Tab 2 — klasifikasi massal
# ----------------------------------------------------------------------------

with tab2:
    judul_seksi(
        "Klasifikasi banyak teks sekaligus",
        "Unggah <b>PDF</b> (misalnya Buku Bahasa Indonesia Kelas V) atau <b>CSV</b>. "
        "Teks dipecah otomatis, bisa Anda saring dulu, lalu diklasifikasikan sekaligus.",
    )

    berkas = st.file_uploader("File PDF atau CSV", type=["pdf", "csv"], key="batch")

    df_in = None      # data yang akan diklasifikasi
    kolom = None      # nama kolom teks

    # ---------------------------------------------------------------- PDF ----
    if berkas is not None and berkas.name.lower().endswith(".pdf"):
        isi_pdf = berkas.getvalue()

        try:
            with st.spinner("Menghitung jumlah halaman…"):
                total_hal = jumlah_halaman_pdf(isi_pdf)
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal membuka PDF: {e}")
            total_hal = 0

        if total_hal:
            st.success(
                f"PDF terbuka — **{total_hal} halaman**, "
                f"{len(isi_pdf) / 1e6:.1f} MB."
            )

            # Halaman dibaca sesuai permintaan, bukan seluruh buku sekaligus:
            # buku bergambar berukuran besar bisa memakan waktu sangat lama.
            bawaan_akhir = min(10, total_hal)
            c1, c2, c3 = st.columns(3)
            hal_awal = c1.number_input("Halaman awal", 1, total_hal, 1)
            hal_akhir = c2.number_input("Halaman akhir", 1, total_hal, bawaan_akhir)
            mode = c3.selectbox("Pecah teks", ["Per kalimat", "Per paragraf"])

            min_kata = st.slider(
                "Panjang minimum (jumlah kata)", 1, 25, 5,
                help="Menyaring nomor halaman, judul pendek, dan potongan yang bukan kalimat utuh.",
            )

            if hal_awal > hal_akhir:
                st.warning("Halaman awal melebihi halaman akhir.")
                df_hal = None
            else:
                n_pilih = hal_akhir - hal_awal + 1
                if n_pilih > 60:
                    st.info(
                        f"{n_pilih} halaman dipilih. Buku bergambar membutuhkan sekitar "
                        "1–3 detik per halaman, jadi ini bisa memakan beberapa menit. "
                        "Untuk penjajakan awal, cukup 10–20 halaman dulu.",
                    )

                st.caption(
                    "Halaman baru dibaca setelah tombol ditekan, jadi mengubah pengaturan "
                    "di atas tidak memicu pembacaan ulang."
                )

                if st.button(f"Baca halaman {hal_awal}–{hal_akhir}", type="secondary"):
                    st.session_state["pdf_dibaca"] = (hal_awal, hal_akhir)

                dibaca = st.session_state.get("pdf_dibaca")
                df_hal = None
                if dibaca:
                    try:
                        df_hal = ekstrak_pdf(isi_pdf, dibaca[0], dibaca[1])
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Gagal membaca PDF: {e}")

            if df_hal is not None and len(df_hal):
                total_char = int(df_hal["teks_halaman"].str.len().sum())

                if total_char < 50:
                    st.error(
                        f"**Halaman {dibaca[0]}–{dibaca[1]} tidak mengandung teks yang bisa dibaca** "
                        f"({total_char} karakter). Kemungkinan besar berupa hasil pindaian (gambar). "
                        "PDF seperti ini perlu diproses OCR lebih dulu — misalnya dengan "
                        "`pytesseract` + `pdf2image` di Colab — sebelum bisa diklasifikasikan.",
                    )
                else:
                    st.caption(
                        f"{total_char:,} karakter terbaca dari halaman "
                        f"{dibaca[0]}–{dibaca[1]}.".replace(",", ".")
                    )
                    pilih = df_hal

                    potongan = []
                    for _, r in pilih.iterrows():
                        for p in pecah_teks(r["teks_halaman"], mode):
                            if layak_diklasifikasi(p, min_kata):
                                potongan.append({"halaman": r["halaman"], "teks": p})

                    if not potongan:
                        st.warning(
                            "Tidak ada teks yang lolos penyaringan. Coba turunkan panjang "
                            "minimum atau ganti mode pemecahan.",
                        )
                    else:
                        df_pdf = pd.DataFrame(potongan)
                        st.write(
                            f"**{len(df_pdf)} teks** siap diklasifikasikan "
                            f"dari halaman {hal_awal}–{hal_akhir}."
                        )
                        st.caption(
                            "Hapus centang pada baris yang bukan bagian teks bacaan "
                            "(judul bab, instruksi soal, daftar isi) sebelum menjalankan klasifikasi."
                        )

                        df_pdf.insert(0, "pakai", True)
                        df_edit = st.data_editor(
                            df_pdf,
                            width="stretch",
                            height=340,
                            hide_index=True,
                            disabled=["halaman", "teks"],
                            column_config={
                                "pakai": st.column_config.CheckboxColumn("Pakai", width="small"),
                                "halaman": st.column_config.NumberColumn("Hal.", width="small"),
                                "teks": st.column_config.TextColumn("Teks", width="large"),
                            },
                            key="editor_pdf",
                        )

                        df_in = df_edit[df_edit["pakai"]].drop(columns=["pakai"]).reset_index(drop=True)
                        kolom = "teks"
                        if len(df_in) != len(df_pdf):
                            st.caption(f"{len(df_in)} dari {len(df_pdf)} teks dipilih.")

    # ---------------------------------------------------------------- CSV ----
    elif berkas is not None:
        pemisah = st.radio("Pemisah kolom", [";", ","], horizontal=True, key="sep_batch")
        try:
            df_csv = pd.read_csv(berkas, sep=pemisah)
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal membaca CSV: {e}")
            df_csv = None

        if df_csv is not None and not df_csv.empty:
            st.write(f"**{len(df_csv)} baris · {len(df_csv.columns)} kolom**")
            st.dataframe(df_csv.head(), width="stretch")
            kolom = st.selectbox("Kolom yang berisi teks", list(df_csv.columns))
            df_in = df_csv

    # ------------------------------------------------- proses klasifikasi ----
    if df_in is not None and kolom is not None and len(df_in):
        if st.button("Jalankan klasifikasi", type="primary", disabled=(model is None)):
            teks_list = df_in[kolom].fillna("").astype(str).tolist()

            bar = st.progress(0.0, text="Memproses…")
            hasil = []
            ukuran = 32
            for i in range(0, len(teks_list), ukuran):
                hasil.append(
                    predict(teks_list[i : i + ukuran], tokenizer, model, device, max_length)
                )
                bar.progress(min((i + ukuran) / len(teks_list), 1.0), text="Memproses…")
            bar.empty()

            probs = np.vstack(hasil)
            df_out = df_in.copy()
            df_out["prediksi"] = [LABELS[i] for i in probs.argmax(axis=1)]
            df_out["keyakinan"] = probs.max(axis=1).round(4)
            for j, lab in enumerate(LABELS):
                df_out[f"skor_{lab.lower()}"] = probs[:, j].round(4)

            st.success(f"Selesai — {len(df_out)} teks diklasifikasikan.")

            # Ringkasan sebaran hasil
            sebaran = (
                df_out["prediksi"].value_counts()
                .reindex(LABELS).fillna(0).astype(int).reset_index()
            )
            sebaran.columns = ["Kategori", "Jumlah"]

            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                st.write("**Sebaran hasil klasifikasi**")
                grafik = alt.Chart(sebaran).mark_bar(cornerRadiusEnd=4, height=30).encode(
                    y=alt.Y("Kategori:N", sort=LABELS, title=None,
                            axis=alt.Axis(domain=False, ticks=False)),
                    x=alt.X("Jumlah:Q", title=None,
                            axis=alt.Axis(grid=True, gridColor="#e6e9ef",
                                          domain=False, ticks=False, labelColor="#898781")),
                    color=alt.Color(
                        "Kategori:N",
                        scale=alt.Scale(domain=LABELS,
                                        range=[LABEL_COLORS[c] for c in LABELS]),
                        legend=None,
                    ),
                    tooltip=["Kategori:N", "Jumlah:Q"],
                ).properties(height=130)
                label_ang = alt.Chart(sebaran).mark_text(
                    align="left", dx=6, fontSize=12, color="#52514e"
                ).encode(
                    y=alt.Y("Kategori:N", sort=LABELS),
                    x=alt.X("Jumlah:Q"),
                    text="Jumlah:Q",
                )
                st.altair_chart(gaya_grafik(grafik + label_ang), width="stretch")
            with c2:
                st.write("**Tabel sebaran**")
                st.dataframe(sebaran, width="stretch", hide_index=True)

            st.write("**Hasil lengkap**")
            st.dataframe(df_out, width="stretch")

            buf = io.StringIO()
            df_out.to_csv(buf, index=False, sep=";")
            st.download_button(
                "Unduh hasil (CSV)",
                data=buf.getvalue().encode("utf-8"),
                file_name="hasil_klasifikasi.csv",
                mime="text/csv",
                type="primary",
            )


# ----------------------------------------------------------------------------
# Tab 3 — evaluasi model
# ----------------------------------------------------------------------------

with tab3:
    judul_seksi(
        "Evaluasi performa model",
        "Unggah data uji yang <b>berlabel</b> untuk menghitung accuracy, precision, recall, "
        "F1-score, dan confusion matrix. Gunakan data yang tidak dipakai saat pelatihan.",
    )

    berkas_uji = st.file_uploader("File CSV data uji", type=["csv"], key="eval")

    if berkas_uji is not None:
        pemisah_uji = st.radio("Pemisah kolom", [";", ","], horizontal=True, key="sep_eval")
        try:
            df_uji = pd.read_csv(berkas_uji, sep=pemisah_uji)
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal membaca CSV: {e}")
            df_uji = None

        if df_uji is not None and not df_uji.empty:
            st.dataframe(df_uji.head(), width="stretch")

            c1, c2 = st.columns(2)
            kolom_teks = c1.selectbox("Kolom teks", list(df_uji.columns), key="k_teks")
            kolom_label = c2.selectbox("Kolom label aktual", list(df_uji.columns), key="k_label")

            st.caption(
                "Kolom label boleh berisi angka (0/1/2) atau nama kategori "
                "(Berkesadaran/Bermakna/Menyenangkan)."
            )

            if st.button("Hitung evaluasi", type="primary", disabled=(model is None)):
                from sklearn.metrics import (
                    accuracy_score,
                    classification_report,
                    confusion_matrix,
                    precision_recall_fscore_support,
                )

                # Normalisasi label aktual menjadi indeks 0..2
                mentah = df_uji[kolom_label]
                peta = {nama.lower(): i for i, nama in enumerate(LABELS)}
                if pd.api.types.is_numeric_dtype(mentah):
                    y_true = mentah.astype(int).to_numpy()
                else:
                    y_true = mentah.astype(str).str.strip().str.lower().map(peta).to_numpy()

                if pd.isna(y_true).any():
                    st.error(
                        "Sebagian label aktual tidak dikenali. Pastikan isinya 0/1/2 atau "
                        f"salah satu dari: {', '.join(LABELS)}.",
                    )
                else:
                    y_true = y_true.astype(int)
                    teks_uji = df_uji[kolom_teks].fillna("").astype(str).tolist()

                    with st.spinner("Menghitung prediksi…"):
                        probs = predict(teks_uji, tokenizer, model, device, max_length)
                    y_pred = probs.argmax(axis=1)

                    akurasi = accuracy_score(y_true, y_pred)
                    p, r, f1, _ = precision_recall_fscore_support(
                        y_true, y_pred, average="macro", zero_division=0
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{akurasi:.2%}")
                    m2.metric("Precision (macro)", f"{p:.2%}")
                    m3.metric("Recall (macro)", f"{r:.2%}")
                    m4.metric("F1-score (macro)", f"{f1:.2%}")

                    st.divider()

                    g1, g2 = st.columns([1, 1], gap="large")

                    with g1:
                        st.write("**Confusion matrix**")
                        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
                        st.altair_chart(chart_confusion_matrix(cm), width="stretch")
                        benar, total = int(np.trace(cm)), int(cm.sum())
                        st.caption(
                            f"{benar} dari {total} data uji diklasifikasikan dengan benar "
                            f"({benar / total:.2%}); {total - benar} data salah."
                        )

                    with g2:
                        st.write("**Laporan per kelas**")
                        rep = classification_report(
                            y_true, y_pred, labels=list(range(len(LABELS))),
                            target_names=LABELS, output_dict=True, zero_division=0,
                        )
                        df_rep = pd.DataFrame(
                            [
                                {
                                    "Kelas": lab,
                                    "Precision": rep[lab]["precision"],
                                    "Recall": rep[lab]["recall"],
                                    "F1-score": rep[lab]["f1-score"],
                                    "Jumlah data": int(rep[lab]["support"]),
                                }
                                for lab in LABELS
                            ]
                        )
                        st.dataframe(
                            df_rep.style.format(
                                {"Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                    # Daftar kesalahan klasifikasi — bahan analisis untuk bab pembahasan
                    salah = np.where(y_true != y_pred)[0]
                    if len(salah):
                        with st.expander(f"Lihat {len(salah)} data yang salah diklasifikasikan"):
                            st.dataframe(
                                pd.DataFrame(
                                    {
                                        "Teks": [teks_uji[i] for i in salah],
                                        "Aktual": [LABELS[y_true[i]] for i in salah],
                                        "Prediksi": [LABELS[y_pred[i]] for i in salah],
                                        "Keyakinan": probs[salah].max(axis=1).round(4),
                                    }
                                ),
                                width="stretch",
                                hide_index=True,
                            )


st.markdown(
    '<div class="footer">'
    '<div><div class="footer-nama">Pascalifran Hendrawan</div>'
    '<div class="footer-meta">NPM 065121171<br>Program Studi Ilmu Komputer, FMIPA<br>'
    "Universitas Pakuan, Bogor</div></div>"
    '<div class="footer-judul">Analisis Pembelajaran Mendalam Melalui Klasifikasi Teks Buku '
    "Bahasa Indonesia Berbasis Bidirectional Encoder Representations from Transformers (BERT)</div>"
    "</div>",
    unsafe_allow_html=True,
)

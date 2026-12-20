"""
Geng Mall — dashboard segmentasi pelanggan mall.
Final Project DMV. Metode mengikuti notebook: StandardScaler -> PCA ->
K-Means / K-Medoids / Agglomerative / DBSCAN / K-Prototypes + Isolation Forest.
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from sklearn_extra.cluster import KMedoids
except Exception:  # dipakai versi sendiri kalau sklearn-extra tidak ada
    KMedoids = None
try:
    from kmodes.kprototypes import KPrototypes
except Exception:
    KPrototypes = None

RS = 42
INC, SPD, AGE = "Annual Income (k$)", "Spending Score (1-100)", "Age"
NUM = [AGE, INC, SPD]

INK = "#2B2118"
CREAM = "#FFF4E0"
TOMATO = "#FF5A3C"
MUSTARD = "#FFC53D"
TEAL = "#2EC4B6"
PINK = "#FF9EC4"
BLUE = "#5B8DEF"
GREY = "#B9AE9C"

st.set_page_config(page_title="Geng Mall", page_icon="🛒", layout="wide")

# --------------------------------------------------------------------------
# Tampilan
# --------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Nunito:wght@400;600;700&family=Caveat:wght@600&display=swap');

.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp input, .stApp textarea {{ font-family: 'Nunito', sans-serif; }}
.stApp {{ color:{INK}; }}
h1,h2,h3,h4 {{ font-family:'Fredoka', sans-serif !important; color:{INK}; letter-spacing:-0.3px; }}
.stApp {{
  background-color:{CREAM};
  background-image: radial-gradient({INK}22 1.2px, transparent 1.2px);
  background-size: 22px 22px;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1200px; }}

[data-testid="stSidebar"] {{
  background:{MUSTARD}55; border-right:3px solid {INK};
}}

/* tabs jadi tombol permen */
.stTabs [role="tablist"] {{ gap:12px; border-bottom:none !important; flex-wrap:wrap; padding:4px 4px 10px; }}
.stTabs [role="tab"] {{
  font-family:'Fredoka',sans-serif; font-size:1.02rem; font-weight:500;
  background:#fff; border:3px solid {INK}; border-radius:999px;
  padding:6px 18px; height:auto; box-shadow:3px 3px 0 {INK}; color:{INK};
}}
.stTabs [role="tab"] p {{ font-family:'Fredoka',sans-serif; margin:0; }}
.stTabs [role="tab"][aria-selected="true"] {{ background:{TOMATO}; color:#fff; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color:#fff; }}
.stTabs [role="tab"]:hover {{ background:{MUSTARD}; }}
.stTabs [role="tab"][aria-selected="true"]:hover {{ background:{TOMATO}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [role="tablist"] + div, .stTabs [role="tablist"]::after {{ display:none !important; }}

/* kartu-kartu */
.sticker {{
  background:#fff; border:3px solid {INK}; border-radius:16px;
  box-shadow:5px 5px 0 {INK}; padding:14px 16px; margin-bottom:14px;
}}
.sticker .lbl {{ font-family:'Caveat',cursive; font-size:1.25rem; line-height:1; }}
.sticker .val {{ font-family:'Fredoka',sans-serif; font-size:2.1rem; font-weight:600; line-height:1.15; }}
.sticker .sub {{ font-size:.85rem; opacity:.75; }}
.tilt-l {{ transform:rotate(-1.2deg); }}
.tilt-r {{ transform:rotate(1.2deg); }}

.geng {{ border:3px solid {INK}; border-radius:18px; box-shadow:5px 5px 0 {INK};
  padding:14px 16px; min-height:250px; margin-bottom:14px; }}
.geng h4 {{ margin:0 0 2px 0; font-size:1.25rem; }}
.geng .quote {{ font-family:'Caveat',cursive; font-size:1.2rem; line-height:1.1; margin:2px 0 10px; }}
.geng table {{ width:100%; font-size:.9rem; border-collapse:collapse; }}
.geng td {{ padding:2px 0; border-top:1.5px dashed {INK}55; }}
.geng td:last-child {{ text-align:right; font-weight:700; }}

.hero {{ display:flex; align-items:center; gap:18px; margin-bottom:6px; }}
.hero h1 {{ font-size:3rem; margin:0; line-height:1; }}
.hero .tag {{ font-family:'Caveat',cursive; font-size:1.6rem; margin-top:2px; }}
.cart {{ animation: goyang 2.6s ease-in-out infinite; transform-origin:50% 90%; }}
@keyframes goyang {{ 0%,100%{{transform:rotate(-4deg)}} 50%{{transform:rotate(4deg)}} }}

.note {{ background:{MUSTARD}; border:3px dashed {INK}; border-radius:14px; padding:10px 14px; margin:8px 0 14px; }}
.bisik {{ font-family:'Caveat',cursive; font-size:1.3rem; opacity:.85; margin:-4px 0 8px; }}

div[data-testid="stDataFrame"] {{ border:3px solid {INK}; border-radius:12px; overflow:hidden; }}
.stDownloadButton button, .stButton button {{
  border:3px solid {INK}; border-radius:12px; box-shadow:3px 3px 0 {INK};
  font-family:'Fredoka',sans-serif; background:{TEAL}; color:{INK}; font-weight:600;
}}
</style>
""",
    unsafe_allow_html=True,
)

CART_SVG = f"""
<svg class="cart" viewBox="0 0 120 100" width="92" height="77" xmlns="http://www.w3.org/2000/svg">
  <path d="M4 10 H22 L34 62 H92 L104 26 H28" fill="none" stroke="{INK}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M28 26 H104 L92 62 H34 Z" fill="{MUSTARD}" stroke="{INK}" stroke-width="5" stroke-linejoin="round"/>
  <circle cx="55" cy="40" r="4.5" fill="{INK}"/><circle cx="79" cy="40" r="4.5" fill="{INK}"/>
  <path d="M58 49 Q67 59 76 49" fill="none" stroke="{INK}" stroke-width="3.5" stroke-linecap="round"/>
  <circle cx="47" cy="49" r="4.5" fill="{PINK}"/><circle cx="87" cy="49" r="4.5" fill="{PINK}"/>
  <circle cx="42" cy="82" r="9" fill="{TEAL}" stroke="{INK}" stroke-width="5"/>
  <circle cx="86" cy="82" r="9" fill="{TEAL}" stroke="{INK}" stroke-width="5"/>
</svg>"""


def stat_card(label, value, sub="", color="#fff", tilt="tilt-l"):
    return (
        f'<div class="sticker {tilt}" style="background:{color}">'
        f'<div class="lbl">{label}</div><div class="val">{value}</div>'
        f'<div class="sub">{sub}</div></div>'
    )


def sticker(fig, height=380, title=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFBF2",
        font=dict(family="Nunito, sans-serif", color=INK, size=13),
        margin=dict(l=12, r=12, t=52 if title else 20, b=12),
        title=dict(text=title, font=dict(family="Fredoka, sans-serif", size=19), x=0.01) if title else None,
        legend=dict(bgcolor="rgba(255,255,255,.7)", bordercolor=INK, borderwidth=2),
    )
    fig.update_xaxes(gridcolor="#EBDDBF", linecolor=INK, linewidth=2, zeroline=False)
    fig.update_yaxes(gridcolor="#EBDDBF", linecolor=INK, linewidth=2, zeroline=False)
    fig.update_traces(marker_line_color=INK, marker_line_width=1.5, selector=dict(type="scatter"))
    return fig


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def data_tiruan(seed=7):
    """Data tiruan yang bentuknya mirip Mall Customers (200 baris, 5 kelompok)."""
    rng = np.random.default_rng(seed)
    spec = [  # n, inc(mu,sd), spd(mu,sd), age(mu,sd)
        (81, (55, 8), (50, 8), (43, 12)),
        (39, (87, 14), (82, 9), (33, 4)),
        (35, (88, 14), (17, 10), (41, 10)),
        (22, (26, 7), (79, 10), (25, 5)),
        (23, (26, 7), (20, 10), (45, 12)),
    ]
    rows = []
    for n, (im, isd), (sm, ssd), (am, asd) in spec:
        rows.append(
            pd.DataFrame(
                {
                    AGE: rng.normal(am, asd, n),
                    INC: rng.normal(im, isd, n),
                    SPD: rng.normal(sm, ssd, n),
                }
            )
        )
    d = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    d[AGE] = d[AGE].clip(18, 70).round().astype(int)
    d[INC] = d[INC].clip(15, 137).round().astype(int)
    d[SPD] = d[SPD].clip(1, 99).round().astype(int)
    d.insert(0, "CustomerID", np.arange(1, len(d) + 1))
    d.insert(1, "Gender", rng.choice(["Female", "Male"], len(d), p=[0.56, 0.44]))
    return d


def muat_data(upload):
    """Urutan: file upload -> csv di folder -> data tiruan."""
    if upload is not None:
        return pd.read_csv(upload), "upload"
    for nama in ["Mall_Customers_(1).csv", "Mall_Customers.csv", "mall_customers.csv"]:
        if os.path.exists(nama):
            return pd.read_csv(nama), "lokal"
    return data_tiruan(), "tiruan"


def bersihkan(df):
    """Sama seperti tahap preprocessing di notebook."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    wajib = ["CustomerID", "Gender", AGE, INC, SPD]
    hilang = [c for c in wajib if c not in df.columns]
    if hilang:
        raise ValueError(", ".join(hilang))
    d = df.drop_duplicates().copy()
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].fillna(d[c].median())
    d["Gender"] = d["Gender"].astype(str).str.strip()
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def kmedoids_sendiri(X, k, seed=RS, iters=100):
    """K-Medoids ala Voronoi-iteration, cadangan kalau sklearn-extra tidak terpasang."""
    rng = np.random.default_rng(seed)
    D = pairwise_distances(X)
    n = len(X)
    med = [int(rng.integers(n))]
    while len(med) < k:
        d2 = D[:, med].min(axis=1) ** 2
        med.append(int(rng.choice(n, p=d2 / d2.sum())))
    med = np.array(med)
    for _ in range(iters):
        lab = D[:, med].argmin(axis=1)
        baru = med.copy()
        for j in range(k):
            idx = np.where(lab == j)[0]
            if len(idx):
                baru[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
        if np.array_equal(baru, med):
            break
        med = baru
    return D[:, med].argmin(axis=1)


@st.cache_data(show_spinner=False)
def hitung_label(algo, Xs, Xm, k, eps, ms):
    if algo == "K-Means":
        return KMeans(n_clusters=k, random_state=RS, n_init=10).fit_predict(Xs)
    if algo == "K-Medoids":
        if KMedoids is not None:
            return KMedoids(n_clusters=k, random_state=RS, metric="euclidean",
                            method="pam", init="k-medoids++").fit_predict(Xs)
        return kmedoids_sendiri(Xs, k)
    if algo == "Agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
    if algo == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
    if algo == "K-Prototypes":
        return KPrototypes(n_clusters=k, init="Cao", n_init=5, random_state=RS).fit_predict(Xm, categorical=[3])
    raise ValueError(algo)


@st.cache_data(show_spinner=False)
def hitung_pca(Xs):
    p = PCA(n_components=2, random_state=RS)
    return p.fit_transform(Xs), p.explained_variance_ratio_


@st.cache_data(show_spinner=False)
def kurva_k(Xs):
    ks = list(range(2, 11))
    ine, sil = [], []
    for k in ks:
        m = KMeans(n_clusters=k, random_state=RS, n_init=10).fit(Xs)
        ine.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    return ks, ine, sil


@st.cache_data(show_spinner=False)
def hitung_anomali(Xs, kontaminasi):
    m = IsolationForest(n_estimators=200, contamination=kontaminasi, random_state=RS)
    pred = m.fit_predict(Xs)
    return pred, -m.decision_function(Xs)


def metrik(Xs, lab):
    ada = set(lab)
    noise = float(np.mean(lab == -1))
    mask = lab != -1
    if len(set(lab[mask])) >= 2:
        return dict(
            Silhouette=silhouette_score(Xs[mask], lab[mask]),
            Davies_Bouldin=davies_bouldin_score(Xs[mask], lab[mask]),
            Calinski_Harabasz=calinski_harabasz_score(Xs[mask], lab[mask]),
            Cluster=len(ada) - (1 if -1 in ada else 0),
            Noise=noise,
        )
    return dict(Silhouette=np.nan, Davies_Bouldin=np.nan, Calinski_Harabasz=np.nan,
                Cluster=len(ada) - (1 if -1 in ada else 0), Noise=noise)


# --------------------------------------------------------------------------
# Nama & karakter tiap geng
# --------------------------------------------------------------------------
PERSONA = {
    "sultan": ("Sultan Checkout", "Dompet tebal, tangan gesit. Kasir hafal wajahnya.", TOMATO),
    "irit": ("Sultan Irit", "Uang banyak, tapi cuma lihat-lihat. Tanya harga, lalu pergi.", BLUE),
    "hore": ("Kere Hore", "Gaji pas-pasan, kantong belanja penuh. Tanggal tua? Urusan nanti.", PINK),
    "hemat": ("Anak Kos Hemat", "Ke mall demi AC gratis dan tester parfum.", TEAL),
    "biasa": ("Si Biasa Aja", "Beli kalau perlu, pulang kalau capek. Tidak drama.", MUSTARD),
}


def beri_nama(df, lab):
    """Tebak karakter geng dari posisi rata-ratanya terhadap median pendapatan & belanja."""
    mi, ms_ = df[INC].median(), df[SPD].median()
    si, ss = df[INC].std(), df[SPD].std()
    kunci = {}
    for l in sorted(set(lab)):
        if l == -1:
            continue
        m = df[lab == l]
        dx, dy = (m[INC].mean() - mi) / si, (m[SPD].mean() - ms_) / ss
        if np.hypot(dx, dy) < 0.55:
            k = "biasa"
        elif dx >= 0 and dy >= 0:
            k = "sultan"
        elif dx >= 0:
            k = "irit"
        elif dy >= 0:
            k = "hore"
        else:
            k = "hemat"
        kunci.setdefault(k, []).append((l, m[AGE].mean()))
    out = {}
    for k, anggota in kunci.items():
        nama, quote, warna = PERSONA[k]
        anggota.sort(key=lambda t: t[1])
        for i, (l, _) in enumerate(anggota):
            if len(anggota) == 1:
                n = nama
            elif len(anggota) == 2:
                n = f"{nama} ({'yang lebih muda' if i == 0 else 'yang lebih senior'})"
            else:
                n = f"{nama} #{i + 1}"
            out[l] = dict(nama=n, quote=quote, warna=warna)
    if -1 in set(lab):
        out[-1] = dict(nama="Nyasar (noise)", quote="Tidak cocok masuk geng mana pun. Mungkin memang begitu orangnya.", warna=GREY)
    return out


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Ruang kendali")
    st.markdown('<div class="bisik">putar-putar, gak bakal rusak kok</div>', unsafe_allow_html=True)
    upload = st.file_uploader("CSV Mall Customers", type="csv", help="Kolom: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)")
    algo = st.selectbox(
        "Pakai algoritma apa?",
        ["K-Means", "K-Medoids", "Agglomerative", "K-Prototypes", "DBSCAN"],
        help="K-Prototypes ikut mempertimbangkan gender; yang lain hanya angka.",
    )
    if algo == "DBSCAN":
        eps = st.slider("eps (seberapa dekat dianggap tetangga)", 0.2, 1.5, 0.6, 0.05)
        min_s = st.slider("min_samples", 2, 10, 5)
        k = 5
    else:
        k = st.slider("Mau berapa geng?", 2, 8, 5)
        eps, min_s = 0.6, 5
    st.markdown("---")
    st.caption("Parameter bawaan sama dengan notebook: k = 5, eps = 0.6, min_samples = 5, contamination = 0.05, seed 42.")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    f"""<div class="hero">{CART_SVG}<div>
    <h1>Geng Mall</h1>
    <div class="tag">siapa yang belanja, siapa yang cuma numpang AC</div></div></div>""",
    unsafe_allow_html=True,
)

try:
    mentah, sumber = muat_data(upload)
    data = bersihkan(mentah)
except Exception as e:
    st.error(f"CSV-nya belum cocok. Kolom yang kurang atau bermasalah: {e}")
    st.stop()

if sumber == "tiruan":
    st.markdown(
        '<div class="note"><b>Catatan:</b> belum ada CSV, jadi sekarang pakai <b>data tiruan</b> '
        "(200 pelanggan, bentuknya dibuat mirip Mall Customers). Upload CSV aslimu di sidebar kiri "
        "dan semua grafik langsung ikut berganti.</div>",
        unsafe_allow_html=True,
    )

Xs = StandardScaler().fit_transform(data[NUM])
Xm = data[[AGE, INC, SPD, "Gender"]].astype(object).to_numpy()
Xp, var = hitung_pca(Xs)

if algo == "K-Prototypes" and KPrototypes is None:
    st.error("Library `kmodes` belum terpasang. Jalankan: pip install kmodes")
    st.stop()

lab = np.asarray(hitung_label(algo, Xs, Xm, k, eps, min_s))
info = beri_nama(data, lab)
data["Geng"] = [info[l]["nama"] for l in lab]
peta_warna = {v["nama"]: v["warna"] for v in info.values()}
urut_geng = [info[l]["nama"] for l in sorted(info)]
data["Cewek"] = (data["Gender"].str.lower() == "female").astype(int)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Kenalan dulu", "Bagi-bagi geng", "Berapa geng yang pas?", "Adu algoritma", "Tukang aneh"]
)

# --------------------------------------------------------------------------
# 1. EDA
# --------------------------------------------------------------------------
with tab1:
    c = st.columns(4)
    boros = data.loc[data[SPD].idxmax()]
    kaya = data.loc[data[INC].idxmax()]
    c[0].markdown(stat_card("jumlah pelanggan", f"{len(data)}", f"{data['Cewek'].mean()*100:.0f}% cewek", "#fff", "tilt-l"), unsafe_allow_html=True)
    c[1].markdown(stat_card("rata-rata usia", f"{data[AGE].mean():.0f} th", f"termuda {data[AGE].min()}, tertua {data[AGE].max()}", "#FFD9E6", "tilt-r"), unsafe_allow_html=True)
    c[2].markdown(stat_card("rata-rata pendapatan", f"${data[INC].mean():.0f}k", f"paling tajir: ID {int(kaya['CustomerID'])} (${kaya[INC]:.0f}k)", "#CFF3EE", "tilt-l"), unsafe_allow_html=True)
    c[3].markdown(stat_card("rata-rata skor belanja", f"{data[SPD].mean():.0f}", f"paling boros: ID {int(boros['CustomerID'])} ({boros[SPD]:.0f})", "#FFE9B0", "tilt-r"), unsafe_allow_html=True)

    kiri, kanan = st.columns([3, 2])
    with kiri:
        var_pilih = st.radio("Lihat sebaran apa?", NUM, horizontal=True)
        f = px.histogram(data, x=var_pilih, nbins=20, marginal="box", color_discrete_sequence=[TOMATO])
        f.update_traces(marker_line_color=INK, marker_line_width=2, selector=dict(type="histogram"))
        st.plotly_chart(sticker(f, 360, f"Sebaran {var_pilih}"), width="stretch")
    with kanan:
        g = data["Gender"].value_counts().reset_index()
        g.columns = ["Gender", "n"]
        f = px.bar(g, x="Gender", y="n", color="Gender", text="n",
                   color_discrete_map={"Female": PINK, "Male": BLUE})
        f.update_traces(marker_line_color=INK, marker_line_width=2, textposition="outside", showlegend=False)
        f.update_layout(showlegend=False)
        st.plotly_chart(sticker(f, 360, "Cewek vs cowok"), width="stretch")

    kiri, kanan = st.columns(2)
    with kiri:
        f = px.scatter(data, x=INC, y=SPD, color="Gender", hover_data=["CustomerID", AGE],
                       color_discrete_map={"Female": PINK, "Male": BLUE})
        f.update_traces(marker=dict(size=11, line=dict(width=1.5, color=INK)))
        st.plotly_chart(sticker(f, 380, "Pendapatan vs skor belanja"), width="stretch")
    with kanan:
        corr = data[NUM].corr()
        f = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                      color_continuous_scale=[[0, TEAL], [0.5, "#FFFBF2"], [1, TOMATO]])
        f.update_coloraxes(showscale=False)
        st.plotly_chart(sticker(f, 380, "Siapa dekat sama siapa (korelasi)"), width="stretch")
    with st.expander("Intip tabel datanya"):
        st.dataframe(data[["CustomerID", "Gender"] + NUM], width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 2. Clustering
# --------------------------------------------------------------------------
with tab2:
    n_geng = len([l for l in info if l != -1])
    st.markdown(f"#### {algo} membagi {len(data)} pelanggan jadi {n_geng} geng")
    if algo == "K-Prototypes":
        st.caption("Gender ikut dihitung di sini, jadi pembagiannya bisa sedikit beda dari algoritma lain.")
    ruang = st.radio("Dilihat dari sisi mana?", ["Pendapatan vs belanja", f"Peta PCA (menangkap {var.sum()*100:.0f}% variasi)"], horizontal=True)

    kiri, kanan = st.columns([3, 2])
    with kiri:
        if ruang.startswith("Pendapatan"):
            f = px.scatter(data, x=INC, y=SPD, color="Geng", hover_data=["CustomerID", AGE, "Gender"],
                           color_discrete_map=peta_warna, category_orders={"Geng": urut_geng})
        else:
            tmp = data.assign(PC1=Xp[:, 0], PC2=Xp[:, 1])
            f = px.scatter(tmp, x="PC1", y="PC2", color="Geng", hover_data=["CustomerID", AGE, "Gender"],
                           color_discrete_map=peta_warna, category_orders={"Geng": urut_geng})
            f.update_xaxes(title=f"PC1 ({var[0]*100:.0f}%)")
            f.update_yaxes(title=f"PC2 ({var[1]*100:.0f}%)")
        f.update_traces(marker=dict(size=12, line=dict(width=1.5, color=INK)))
        f.update_layout(legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(sticker(f, 440), width="stretch")
    with kanan:
        ukuran = data["Geng"].value_counts().reindex(urut_geng).reset_index()
        ukuran.columns = ["Geng", "n"]
        f = px.bar(ukuran, y="Geng", x="n", orientation="h", color="Geng", text="n",
                   color_discrete_map=peta_warna)
        f.update_traces(marker_line_color=INK, marker_line_width=2, textposition="outside")
        f.update_layout(showlegend=False)
        f.update_yaxes(autorange="reversed", title=None)
        f.update_xaxes(title="jumlah anggota", range=[0, ukuran["n"].max() * 1.25])
        st.plotly_chart(sticker(f, 440, "Ramai mana gengnya?"), width="stretch")

    st.markdown("#### Kenalan sama tiap geng")
    kolom = st.columns(3)
    for i, l in enumerate(sorted(info)):
        m = data[lab == l]
        v = info[l]
        kolom[i % 3].markdown(
            f"""<div class="geng" style="background:{v['warna']}40">
            <h4>{v['nama']}</h4><div class="quote">{v['quote']}</div>
            <table>
            <tr><td>anggota</td><td>{len(m)} orang ({len(m)/len(data)*100:.0f}%)</td></tr>
            <tr><td>usia rata-rata</td><td>{m[AGE].mean():.0f} tahun</td></tr>
            <tr><td>pendapatan</td><td>${m[INC].mean():.0f}k</td></tr>
            <tr><td>skor belanja</td><td>{m[SPD].mean():.0f}</td></tr>
            <tr><td>porsi cewek</td><td>{m['Cewek'].mean()*100:.0f}%</td></tr>
            </table></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("#### Cek satu pelanggan")
    cid = st.selectbox("Pilih CustomerID", data["CustomerID"].tolist(), label_visibility="collapsed")
    r = data[data["CustomerID"] == cid].iloc[0]
    warna = peta_warna[r["Geng"]]
    st.markdown(
        f"""<div class="sticker" style="background:{warna}55">
        <div class="lbl">pelanggan nomor {int(cid)}</div>
        <div class="val">{r['Geng']}</div>
        <div class="sub">{r['Gender']}, {int(r[AGE])} tahun, pendapatan ${r[INC]:.0f}k, skor belanja {r[SPD]:.0f}</div></div>""",
        unsafe_allow_html=True,
    )

    hasil = data.drop(columns=["Cewek"]).rename(columns={"Geng": f"Geng_{algo}"})
    st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_geng_mall.csv", mime="text/csv")

# --------------------------------------------------------------------------
# 3. Pilih k
# --------------------------------------------------------------------------
with tab3:
    st.markdown("#### Berapa geng yang pas?")
    st.markdown('<div class="bisik">dua alat ukur klasik, dihitung dengan K-Means untuk k = 2 sampai 10</div>', unsafe_allow_html=True)
    ks, ine, sil = kurva_k(Xs)
    f = make_subplots(rows=1, cols=2, subplot_titles=("Elbow: cari siku yang menekuk", "Silhouette: makin tinggi makin rapi"))
    f.add_trace(go.Scatter(x=ks, y=ine, mode="lines+markers", line=dict(color=TOMATO, width=4),
                           marker=dict(size=11, color=MUSTARD, line=dict(width=2, color=INK)), name="inertia"), 1, 1)
    f.add_trace(go.Scatter(x=ks, y=sil, mode="lines+markers", line=dict(color=TEAL, width=4),
                           marker=dict(size=11, color=PINK, line=dict(width=2, color=INK)), name="silhouette"), 1, 2)
    kb = ks[int(np.argmax(sil))]
    f.add_vline(x=k, line_dash="dash", line_color=INK, line_width=2)
    f.update_xaxes(title="jumlah geng (k)", dtick=1)
    f.update_layout(showlegend=False)
    st.plotly_chart(sticker(f, 380), width="stretch")
    st.markdown(
        f"""<div class="sticker tilt-l" style="background:#FFE9B0">
        <div class="lbl">hasil hitungan</div>
        <div class="val">Silhouette tertinggi di k = {kb}</div>
        <div class="sub">Garis putus-putus menandai k pilihanmu sekarang ({k}). Dua grafik ini cuma saran; keputusan akhir tetap soal mana yang masuk akal buat cerita bisnisnya.</div></div>""",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# 4. Bandingkan algoritma
# --------------------------------------------------------------------------
with tab4:
    st.markdown("#### Adu algoritma")
    st.markdown(f'<div class="bisik">semua pakai k = {k}, DBSCAN pakai eps {eps} dan min_samples {min_s}</div>', unsafe_allow_html=True)
    baris = []
    daftar = ["K-Means", "K-Medoids", "Agglomerative", "DBSCAN"] + (["K-Prototypes"] if KPrototypes is not None else [])
    with st.spinner("Lagi adu-aduan..."):
        for a in daftar:
            lb = np.asarray(hitung_label(a, Xs, Xm, k, eps, min_s))
            baris.append({"Algoritma": a, **metrik(Xs, lb)})
    banding = pd.DataFrame(baris)

    f = make_subplots(rows=1, cols=2, subplot_titles=("Silhouette (makin tinggi makin bagus)", "Davies-Bouldin (makin rendah makin bagus)"))
    warna_algo = [TOMATO, TEAL, MUSTARD, BLUE, PINK]
    f.add_trace(go.Bar(x=banding["Algoritma"], y=banding["Silhouette"], marker_color=warna_algo[: len(banding)],
                       marker_line_color=INK, marker_line_width=2, text=banding["Silhouette"].round(3), textposition="outside"), 1, 1)
    f.add_trace(go.Bar(x=banding["Algoritma"], y=banding["Davies_Bouldin"], marker_color=warna_algo[: len(banding)],
                       marker_line_color=INK, marker_line_width=2, text=banding["Davies_Bouldin"].round(3), textposition="outside"), 1, 2)
    f.update_layout(showlegend=False)
    st.plotly_chart(sticker(f, 400), width="stretch")

    ok = banding.dropna(subset=["Silhouette"])
    if len(ok):
        juara = ok.loc[ok["Silhouette"].idxmax()]
        st.markdown(
            f"""<div class="sticker tilt-r" style="background:#CFF3EE">
            <div class="lbl">juara silhouette</div><div class="val">{juara['Algoritma']} ({juara['Silhouette']:.3f})</div>
            <div class="sub">Hati-hati: DBSCAN dinilai tanpa titik noise, jadi skornya bisa kelihatan bagus karena data susahnya sudah dibuang.</div></div>""",
            unsafe_allow_html=True,
        )
    tampil = banding.copy()
    tampil["Noise"] = (tampil["Noise"] * 100).round(1).astype(str) + "%"
    st.dataframe(tampil.round(3), width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 5. Anomali
# --------------------------------------------------------------------------
with tab5:
    st.markdown("#### Tukang aneh")
    st.markdown('<div class="bisik">Isolation Forest mencari pelanggan yang gampang "dipisahkan" dari kerumunan</div>', unsafe_allow_html=True)
    kont = st.slider("Perkiraan porsi pelanggan aneh", 0.01, 0.15, 0.05, 0.01, format="%.2f")
    pred, skor = hitung_anomali(Xs, kont)
    data["Status"] = np.where(pred == -1, "Aneh", "Normal")
    data["Skor_Aneh"] = skor

    kiri, kanan = st.columns([3, 2])
    with kiri:
        f = px.scatter(data, x=INC, y=SPD, color="Status", symbol="Status", hover_data=["CustomerID", AGE, "Gender"],
                       color_discrete_map={"Normal": TEAL, "Aneh": TOMATO},
                       symbol_map={"Normal": "circle", "Aneh": "star"},
                       category_orders={"Status": ["Normal", "Aneh"]})
        f.update_traces(marker=dict(size=11, line=dict(width=1.5, color=INK)), selector=dict(name="Normal"))
        f.update_traces(marker=dict(size=19, line=dict(width=1.5, color=INK)), selector=dict(name="Aneh"))
        st.plotly_chart(sticker(f, 400, f"{(pred == -1).sum()} pelanggan dicurigai"), width="stretch")
    with kanan:
        f = px.histogram(data, x="Skor_Aneh", color="Status", nbins=25,
                         color_discrete_map={"Normal": TEAL, "Aneh": TOMATO}, barmode="overlay")
        f.update_traces(marker_line_color=INK, marker_line_width=1.5, opacity=0.9)
        st.plotly_chart(sticker(f, 400, "Sebaran skor keanehan"), width="stretch")

    top = data[data["Status"] == "Aneh"].sort_values("Skor_Aneh", ascending=False)
    st.dataframe(top[["CustomerID", "Gender", AGE, INC, SPD, "Geng", "Skor_Aneh"]].round(3),
                 width="stretch", hide_index=True)
    st.caption("Aneh belum tentu buruk. Bisa saja itu pelanggan paling berharga, atau cuma orang yang salah masuk toko.")

st.markdown("<br>", unsafe_allow_html=True)
st.caption("Final Project DMV · dibuat dengan Streamlit")

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

try:
    from sklearn_extra.cluster import KMedoids
except Exception:
    KMedoids = None
try:
    from kmodes.kprototypes import KPrototypes
except Exception:
    KPrototypes = None

st.set_page_config(page_title="Segmentasi Belanja Mall", page_icon="🍓", layout="wide")

INK, PINK, MINT, LAV, BUTTER = "#5B3A4A", "#FF7AA2", "#6FCFB0", "#A98BEA", "#FFC15E"
PAL = [PINK, MINT, LAV, BUTTER, "#6BB8EA", "#FF9F7A", "#9BD66B", "#F48FD0"]
RS = 42
DEFAULTS = {"K-Means": 6, "K-Medoids": 5, "Agglomerative": 6, "K-Prototypes": 5}
DB_EPS, DB_MS = 0.3, 6
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}
U, I, S = "Usia", "Pendapatan (k$)", "Skor Belanja"
NUM = [U, I, S]

# ---------------------------------------------------------------- tampilan
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600&family=Nunito:wght@400;600;700&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Nunito', sans-serif; color: #5B3A4A; }
.stApp {
  background-color: #FFF4F7;
  background-image: radial-gradient(#FFD3E1 1.6px, transparent 1.6px);
  background-size: 26px 26px;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1120px; padding-top: 1.5rem; }
h1, h2, h3, h4 { font-family: 'Fredoka', sans-serif !important; font-weight: 600; color: #5B3A4A; letter-spacing: 0; }

.hero { display: flex; align-items: center; gap: 22px; background: #fff; border: 3px solid #5B3A4A;
  border-radius: 34px 34px 34px 10px; box-shadow: 6px 6px 0 #5B3A4A; padding: 18px 28px; margin-bottom: 26px; }
.hero svg { flex: none; }
.hero h1 { margin: 0; font-size: 2.3rem; line-height: 1.1; }
.hero p { margin: 4px 0 0; font-size: 1.02rem; }
.hero p.by { font-size: .85rem; opacity: .75; }

.stTabs [data-baseweb="tab-list"] { gap: 10px; flex-wrap: wrap; border: 0; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs button[data-baseweb="tab"] { background: #fff; border: 2.5px solid #5B3A4A; border-radius: 999px;
  padding: 6px 18px; height: auto; box-shadow: 3px 3px 0 #5B3A4A; }
.stTabs button[data-baseweb="tab"] p { font-family: 'Fredoka', sans-serif; font-size: 1rem; font-weight: 500; }
.stTabs button[aria-selected="true"] { background: #FF7AA2; transform: translate(2px, 2px); box-shadow: 1px 1px 0 #5B3A4A; }
.stTabs button[aria-selected="true"] p { color: #fff; }

.sticker { background: #fff; border: 3px solid #5B3A4A; border-radius: 22px; padding: 14px 18px; box-shadow: 4px 4px 0 #5B3A4A; }
.sticker b { font-family: 'Fredoka', sans-serif; font-size: 1.9rem; display: block; line-height: 1.15; }
.sticker span { font-size: .92rem; }
.s-pink { background: #FFD6E3; } .s-mint { background: #CDF3E4; } .s-lav { background: #E3D9FA; } .s-butter { background: #FFEDB8; }
.persona { background: #fff; border: 3px solid #5B3A4A; border-radius: 28px 28px 28px 8px; box-shadow: 5px 5px 0 #5B3A4A; padding: 20px 24px; }
.persona .face { font-family: 'Fredoka', sans-serif; font-size: 2.4rem; }
.persona h3 { margin: 4px 0 6px; }
.note { background: #FFF; border: 2.5px dashed #5B3A4A; border-radius: 18px; padding: 10px 16px; margin: 6px 0 14px; }

.stButton > button, .stDownloadButton > button { background: #FFC15E; color: #5B3A4A; border: 2.5px solid #5B3A4A;
  border-radius: 999px; box-shadow: 3px 3px 0 #5B3A4A; font-family: 'Fredoka', sans-serif; font-weight: 500; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #FFD27F; color: #5B3A4A; border-color: #5B3A4A; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { border: 2.5px solid #5B3A4A; border-radius: 18px; overflow: hidden; background: #fff; }
[data-testid="stExpander"] { border: 2.5px solid #5B3A4A; border-radius: 18px; background: #fff; }
[data-testid="stFileUploader"] section { background: #FFF; border: 2.5px dashed #5B3A4A; border-radius: 18px; }
@media (max-width: 700px) { .hero { flex-direction: column; text-align: center; } .hero h1 { font-size: 1.8rem; } }
</style>
""", unsafe_allow_html=True)

MASCOT = f"""
<svg width="96" height="96" viewBox="0 0 96 96" aria-hidden="true">
  <path d="M4 14 H13 L16 30" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M34 66 V71 M72 66 V71" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
  <circle cx="34" cy="79" r="8" fill="{BUTTER}" stroke="{INK}" stroke-width="3"/>
  <circle cx="72" cy="79" r="8" fill="{BUTTER}" stroke="{INK}" stroke-width="3"/>
  <circle cx="34" cy="79" r="2.5" fill="{INK}"/><circle cx="72" cy="79" r="2.5" fill="{INK}"/>
  <circle cx="33" cy="18" r="10" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
  <path d="M28 9 Q33 4 38 9 Q33 12 28 9 Z" fill="{MINT}" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>
  <rect x="55" y="6" width="22" height="19" rx="3" fill="{LAV}" stroke="{INK}" stroke-width="3"/>
  <path d="M66 6 V25" stroke="{INK}" stroke-width="2.5"/>
  <ellipse cx="61" cy="4.5" rx="4.5" ry="3" fill="{PINK}" stroke="{INK}" stroke-width="2"/>
  <ellipse cx="71" cy="4.5" rx="4.5" ry="3" fill="{PINK}" stroke="{INK}" stroke-width="2"/>
  <path d="M16 31 H88 L78 66 H26 Z" fill="#fff" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>
  <rect x="12" y="22" width="80" height="9" rx="4.5" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
  <circle cx="40" cy="44" r="3.6" fill="{INK}"/><circle cx="64" cy="44" r="3.6" fill="{INK}"/>
  <ellipse cx="31" cy="53" rx="6" ry="4" fill="#FF9DB9"/><ellipse cx="73" cy="53" rx="6" ry="4" fill="#FF9DB9"/>
  <path d="M47 51 Q52 57 57 51" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
</svg>"""

st.markdown(f"""
<div class="hero">{MASCOT}
  <div><h1>Segmentasi Pelanggan Mall</h1>
  <p>Pelanggan mall dikelompokkan berdasarkan usia, pendapatan, dan kebiasaan belanjanya. Proyek akhir Data Mining and Visualization.</p><p class="by">Proyek akhir DMV oleh Fahrima Novania Renata</p></div>
</div>""", unsafe_allow_html=True)


def show(fig, h=380, key=None):
    fig.update_layout(
        height=h, margin=dict(l=12, r=12, t=52, b=12), paper_bgcolor="#fff", plot_bgcolor="#FFFDFE",
        font=dict(family="Nunito, sans-serif", color=INK), colorway=PAL,
        title=dict(font=dict(family="Fredoka, sans-serif", size=18, color=INK), x=0.02),
        legend=dict(title=None, bgcolor="rgba(255,255,255,0)"),
    )
    fig.update_xaxes(gridcolor="#F8E1EA", linecolor=INK, zeroline=False)
    fig.update_yaxes(gridcolor="#F8E1EA", linecolor=INK, zeroline=False)
    fig.update_traces(marker_line_color=INK, selector=dict(type="scatter", mode="markers"))
    st.plotly_chart(fig, **STRETCH, key=key)


def card(value, label, tone):
    return f'<div class="sticker s-{tone}"><b>{value}</b><span>{label}</span></div>'


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d.columns = [c.strip() for c in d.columns]
    need = ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise ValueError(", ".join(miss))
    d = d.drop_duplicates().rename(columns={"Age": U, "Annual Income (k$)": I, "Spending Score (1-100)": S})
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].fillna(d[c].median())
    d["Gender"] = d["Gender"].astype(str).str.strip().replace({"Female": "Perempuan", "Male": "Laki-laki"})
    return d.reset_index(drop=True)


LOCAL = next((p for p in ["Mall_Customers_(1).csv", "Mall_Customers.csv"] if os.path.exists(p)), None)
with st.expander("Ganti file CSV", expanded=LOCAL is None):
    up = st.file_uploader("Unggah Mall_Customers.csv", type="csv", label_visibility="collapsed")
src = up if up is not None else LOCAL
if src is None:
    note("Belum ada datanya nih. Unggah file <b>Mall_Customers.csv</b> di atas, atau taruh di folder yang sama dengan app.py.")
    st.stop()
try:
    data = clean(pd.read_csv(src))
except Exception as e:
    st.error(f"Kolom yang dibutuhkan belum lengkap: {e}. Pakai kolom CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100).")
    st.stop()

Xs = StandardScaler().fit_transform(data[NUM])
pcs = PCA(n_components=2, random_state=RS).fit_transform(Xs)
evr = PCA(n_components=2, random_state=RS).fit(Xs).explained_variance_ratio_


# ---------------------------------------------------------------- model

def _kmedoids(X, k, seed=RS):
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(X)
    rng = np.random.default_rng(seed)
    med = [int(rng.integers(len(X)))]
    for _ in range(k - 1):
        d = D[:, med].min(1) ** 2
        med.append(int(rng.choice(len(X), p=d / d.sum())))
    med = np.array(med)
    for _ in range(100):
        lab = D[:, med].argmin(1)
        new = med.copy()
        for j in range(k):
            idx = np.where(lab == j)[0]
            if len(idx):
                new[j] = idx[D[np.ix_(idx, idx)].sum(1).argmin()]
        if (new == med).all():
            break
        med = new
    return D[:, med].argmin(1)


ALGOS = ["K-Means", "K-Medoids", "Agglomerative", "DBSCAN", "K-Prototypes"]
if KPrototypes is None:
    ALGOS.remove("K-Prototypes")


@st.cache_data(show_spinner=False)
def fit(algo, df, k, eps, ms):
    X = StandardScaler().fit_transform(df[NUM])
    if algo == "K-Means":
        return KMeans(n_clusters=k, random_state=RS, n_init=10).fit_predict(X)
    if algo == "K-Medoids":
        if KMedoids is None:
            return _kmedoids(X, k)
        return KMedoids(n_clusters=k, random_state=RS, metric="euclidean", method="pam", init="k-medoids++").fit_predict(X)
    if algo == "Agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if algo == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
    mixed = df[NUM + ["Gender"]].to_numpy(dtype=object)
    return KPrototypes(n_clusters=k, init="Cao", n_init=10, random_state=RS).fit_predict(mixed, categorical=[3])


def scores(labels):
    m = labels != -1
    if len(set(labels[m])) < 2:
        return np.nan, np.nan, np.nan
    return (silhouette_score(Xs[m], labels[m]), davies_bouldin_score(Xs[m], labels[m]),
            calinski_harabasz_score(Xs[m], labels[m]))


@st.cache_data(show_spinner=False)
def sweep(algo, df):
    rows = []
    for k in (range(2, 11) if algo == "K-Means" else range(2, 8)):
        row = {"k": k}
        if algo == "K-Prototypes":
            mixed = df[NUM + ["Gender"]].to_numpy(dtype=object)
            row["Cost"] = KPrototypes(n_clusters=k, init="Cao", n_init=5, random_state=RS).fit(mixed, categorical=[3]).cost_
        else:
            lab = fit(algo, df, k, DB_EPS, DB_MS)
            row["Silhouette"] = silhouette_score(Xs, lab)
            row["Davies-Bouldin"] = davies_bouldin_score(Xs, lab)
            if algo == "K-Means":
                row["Inertia"] = KMeans(n_clusters=k, random_state=RS, n_init=10).fit(Xs).inertia_
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def dbscan_grid(df):
    X = StandardScaler().fit_transform(df[NUM])
    rows = []
    for eps in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        for m in [3, 4, 5, 6]:
            lab = DBSCAN(eps=eps, min_samples=m).fit_predict(X)
            ok = lab != -1
            n = len(set(lab[ok]))
            sil = silhouette_score(X[ok], lab[ok]) if n >= 2 else np.nan
            rows.append({"eps": eps, "min_samples": m, "Jumlah geng": n, "Noise": round(float(np.mean(~ok)), 3), "Silhouette": round(sil, 3)})
    return pd.DataFrame(rows).sort_values("Silhouette", ascending=False)


LEVEL = {(0, 0): ("Hemat Cermat", "(｡•́︿•̀｡)"), (0, 1): ("Hemat Santai", "(•ᴗ•)"), (0, 2): ("Si Boros Ceria", "(≧▽≦)"),
         (1, 0): ("Window Shopper", "(¬‿¬)"), (1, 1): ("Pelanggan Santai", "(˶ᵔ ᵕ ᵔ˶)"), (1, 2): ("Fans Belanja", "(｡♥‿♥｡)"),
         (2, 0): ("Kaya tapi Irit", "(￣ω￣)"), (2, 1): ("Mapan Kalem", "(˘▾˘)"), (2, 2): ("Sultan Belanja", "✧(≖ ◡ ≖✿)")}
DESC = {"Hemat Cermat": "Pendapatan kecil dan belanjanya juga ditahan. Mikir panjang sebelum bayar.",
        "Si Boros Ceria": "Pendapatannya belum tinggi tapi belanjanya semangat. Biasanya masih muda.",
        "Sultan Belanja": "Pendapatan tinggi, belanjanya juga tinggi. Pelanggan yang paling dikejar toko.",
        "Kaya tapi Irit": "Pendapatan tinggi tapi jarang jajan di mall. Peluang besar kalau berhasil dibujuk.",
        "Pelanggan Santai": "Pendapatan dan belanjanya di tengah-tengah. Datang, keliling, belanja secukupnya.",
        "Window Shopper": "Pendapatan sedang tapi lebih sering lihat-lihat daripada beli.",
        "Fans Belanja": "Pendapatan sedang dengan skor belanja tinggi. Gampang tergoda promo.",
        "Hemat Santai": "Pendapatan rendah, belanja sedang. Pas-pasan tapi tetap mampir.",
        "Mapan Kalem": "Pendapatan tinggi dengan belanja sedang. Tenang dan terukur."}


def level(v, series):
    lo, hi = series.mean() - 0.4 * series.std(), series.mean() + 0.4 * series.std()
    return 0 if v < lo else 2 if v > hi else 1


def name_clusters(df, labels):
    prof = df.assign(c=labels).query("c != -1").groupby("c")[NUM].mean()
    base = {c: LEVEL[(level(r[I], df[I]), level(r[S], df[S]))][0] for c, r in prof.iterrows()}
    names = {-1: "Noise"}
    for c, r in prof.iterrows():
        same = [x for x in base if base[x] == base[c]]
        if len(same) == 1:
            names[c] = base[c]
            continue
        tag = {0: "muda", 2: "senior"}.get(level(r[U], df[U]))
        names[c] = f"{base[c]} ({tag})" if tag else f"{base[c]} {same.index(c) + 1}"
    counts = pd.Series([v for k_, v in names.items() if k_ != -1]).value_counts()
    seen = {}
    for c in [x for x in names if x != -1]:
        if counts[names[c]] > 1:
            seen[names[c]] = seen.get(names[c], 0) + 1
            names[c] = f"{names[c]} {seen[names[c]]}"
    return names


def base_name(n):
    n = n.split(" (")[0]
    return n.rsplit(" ", 1)[0] if n[-1].isdigit() else n


def profile(df, labels, names):
    t = df.assign(Geng=[names[x] for x in labels])
    g = t.groupby("Geng").agg(Jumlah=("CustomerID", "count"), Usia=(U, "mean"), Pendapatan=(I, "mean"), Skor=(S, "mean")).round(2)
    return g.sort_values("Jumlah", ascending=False)


def dendro_fig():
    dd = dendrogram(linkage(Xs, method="ward"), truncate_mode="lastp", p=30, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(dd["icoord"], dd["dcoord"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=LAV, width=2.5), hoverinfo="skip", showlegend=False))
    fig.update_layout(title="Dendrogram (dipangkas jadi 30 kelompok)", yaxis_title="Jarak", xaxis=dict(showticklabels=False, title="Kelompok pelanggan"))
    return fig


def line(df, x, y, title, color):
    return px.line(df, x=x, y=y, markers=True, title=title).update_traces(
        line_color=color, marker=dict(size=10, line=dict(width=1.5, color=INK)))


tabs = st.tabs(["Kenalan dulu", "Intip data", "Bikin geng", "Adu algoritma", "Pelanggan nyeleneh", "Kamu geng mana?"])

# ---------------------------------------------------------------- kenalan
with tabs[0]:
    c = st.columns(4)
    for col, (v, l, t) in zip(c, [(len(data), "pelanggan", "pink"), (f"{data[U].mean():.0f} th", "rata-rata usia", "mint"),
                                  (f"{data[I].mean():.0f}k$", "rata-rata pendapatan tahunan", "lav"),
                                  (f"{data[S].mean():.0f}", "rata-rata skor belanja", "butter")]):
        col.markdown(card(v, l, t), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Data pelanggan")
        st.dataframe(data.head(12), hide_index=True, **STRETCH)
    with right:
        st.subheader("Alurnya")
        note("Kolom usia, pendapatan, dan skor belanja distandarkan dulu supaya skalanya sama. "
             f"Lalu diringkas jadi dua sumbu lewat PCA (menangkap {evr.sum():.0%} informasi) supaya gampang digambar. "
             "Setelah itu lima algoritma dicoba, dibandingkan, dan tiap gengnya dikasih nama.")
        st.caption("Pakai tab di atas buat jalan-jalan.")

# ---------------------------------------------------------------- eda
with tabs[1]:
    h = st.columns(3)
    for col_, name_, tone in zip(h, NUM, [PINK, MINT, LAV]):
        with col_:
            show(px.histogram(data, x=name_, nbins=20, marginal="box", title=f"Sebaran {name_}", color_discrete_sequence=[tone]).update_traces(
                marker_line_color=INK, marker_line_width=1.5), 320)
    c1, c2 = st.columns([2, 3])
    with c1:
        gc = data["Gender"].value_counts().reset_index()
        show(px.bar(gc, x="Gender", y="count", color="Gender", title="Jumlah pelanggan per gender",
                    color_discrete_sequence=[PINK, MINT]).update_traces(marker_line_color=INK, marker_line_width=1.5), 340)
    with c2:
        long = data[NUM].melt(var_name="Kolom", value_name="Nilai")
        fb = px.box(long, y="Nilai", facet_col="Kolom", color="Kolom", title="Boxplot tiap kolom", color_discrete_sequence=[PINK, MINT, LAV])
        fb.update_yaxes(matches=None, showticklabels=True)
        fb.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        show(fb.update_traces(marker_line_color=INK, line_color=INK).update_layout(showlegend=False), 340)
    c3, c4 = st.columns(2)
    with c3:
        show(px.imshow(data[NUM].corr().round(2), text_auto=True, zmin=-1, zmax=1, title="Korelasi antar kolom",
                       color_continuous_scale=[[0, MINT], [0.5, "#FFFDFE"], [1, PINK]]), 360)
    with c4:
        show(px.scatter(data, x=I, y=S, color="Gender", title="Pendapatan vs skor belanja", color_discrete_sequence=[PINK, MINT],
                        hover_data=["CustomerID", U]).update_traces(marker=dict(size=10, line=dict(width=1.5, color=INK))), 360)

# ---------------------------------------------------------------- clustering
with tabs[2]:
    algo = st.radio("Pilih algoritma", ALGOS, horizontal=True)
    k, eps, ms = DEFAULTS.get(algo, 5), DB_EPS, DB_MS
    p1, p2 = st.columns(2)
    if algo == "DBSCAN":
        eps = p1.slider("eps (jarak tetangga)", 0.2, 1.2, DB_EPS, 0.05, key="eps")
        ms = p2.slider("min_samples", 3, 8, DB_MS, key="ms")
    else:
        k = p1.slider("Jumlah geng (k)", 2, 10, DEFAULTS[algo], key=f"k_{algo}")
        p2.caption(f"Di notebook, {algo} dipakai dengan k = {DEFAULTS[algo]}.")
    labels = fit(algo, data, k, eps, ms)
    names = name_clusters(data, labels)
    sil, dbi, chi = scores(labels)
    m = st.columns(4)
    m[0].markdown(card(len(set(labels) - {-1}), "geng terbentuk", "pink"), unsafe_allow_html=True)
    m[1].markdown(card("-" if np.isnan(sil) else f"{sil:.3f}", "silhouette (makin tinggi makin bagus)", "mint"), unsafe_allow_html=True)
    m[2].markdown(card("-" if np.isnan(dbi) else f"{dbi:.3f}", "Davies-Bouldin (makin rendah makin bagus)", "lav"), unsafe_allow_html=True)
    m[3].markdown(card("-" if np.isnan(chi) else f"{chi:.0f}", "Calinski-Harabasz", "butter"), unsafe_allow_html=True)
    if algo == "DBSCAN":
        st.caption(f"Titik noise: {np.mean(labels == -1):.0%} dari pelanggan. Skor dihitung tanpa noise.")
    st.write("")
    plot = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "Geng": [names[x] for x in labels]})
    plot[I], plot[S], plot[U] = data[I], data[S], data[U]
    cmap = {n: ("#B9B0B5" if n == "Noise" else PAL[i % len(PAL)]) for i, n in enumerate(sorted(set(plot["Geng"])))}
    a, b = st.columns(2)
    with a:
        show(px.scatter(plot, x="PC1", y="PC2", color="Geng", color_discrete_map=cmap, title="Peta PCA",
                        hover_data=[U, I, S]).update_traces(marker=dict(size=10, line=dict(width=1.5, color=INK))), 400)
    with b:
        show(px.scatter(plot, x=I, y=S, color="Geng", color_discrete_map=cmap, title="Pendapatan vs skor belanja",
                        hover_data=[U]).update_traces(marker=dict(size=10, line=dict(width=1.5, color=INK))), 400)

    st.subheader("Pilih jumlah geng yang pas" if algo != "DBSCAN" else "Pilih eps yang pas")
    if algo == "DBSCAN":
        kd = np.sort(NearestNeighbors(n_neighbors=ms).fit(Xs).kneighbors(Xs)[0][:, -1])
        show(px.line(x=np.arange(len(kd)), y=kd, title=f"k-distance plot (k = {ms})",
                     labels={"x": "Pelanggan (diurutkan)", "y": "Jarak ke tetangga ke-k"}).update_traces(line_color=PINK, line_width=3), 320)
        with st.expander("Tabel coba-coba eps dan min_samples"):
            st.dataframe(dbscan_grid(data), hide_index=True, **STRETCH)
    else:
        sw = sweep(algo, data)
        if algo == "K-Prototypes":
            show(line(sw, "k", "Cost", "Cost per jumlah geng (makin turun makin pas)", PINK), 320)
        else:
            s1, s2 = st.columns(2)
            first = line(sw, "k", "Inertia", "Elbow: cari titik tekuknya", PINK) if algo == "K-Means" else line(sw, "k", "Davies-Bouldin", "Davies-Bouldin (makin rendah makin bagus)", PINK)
            with s1:
                show(first, 300)
            with s2:
                show(line(sw, "k", "Silhouette", "Silhouette per jumlah geng", LAV), 300)
            st.caption(f"Silhouette tertinggi ada di k = {int(sw.loc[sw['Silhouette'].idxmax(), 'k'])}.")
        if algo == "Agglomerative":
            show(dendro_fig(), 340)

    st.subheader("Kenalan sama geng-gengnya")
    prof = profile(data, labels, names)
    st.dataframe(prof, **STRETCH)
    g1, g2 = st.columns(2)
    with g1:
        st.caption("Komposisi gender tiap geng")
        gx = pd.crosstab(pd.Series([names[x] for x in labels], name="Geng"), data["Gender"], normalize="index").round(3)
        st.dataframe(gx, **STRETCH)
    with g2:
        st.caption("Geng menurut pendapatan dan belanja (dibelah di median)")
        inc = pd.Series(np.where(data[I] >= data[I].median(), "Pendapatan tinggi", "Pendapatan rendah"))
        spd = pd.Series(np.where(data[S] >= data[S].median(), "belanja tinggi", "belanja rendah"))
        ct = pd.crosstab(pd.Series([names[x] for x in labels], name="Geng"), (inc + ", " + spd).rename("Profil"))
        st.dataframe(ct, **STRETCH)
    out = data.assign(Geng=[names[x] for x in labels])
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode(), f"hasil_{algo.lower()}.csv", "text/csv")

# ---------------------------------------------------------------- bandingkan
with tabs[3]:
    note("Tiap algoritma dijalankan dengan pengaturan akhir dari notebook: K-Means k = 6, K-Medoids k = 5, Agglomerative k = 6, "
         "K-Prototypes k = 5, dan DBSCAN eps 0.3 dengan min_samples 6.")
    rows = []
    for a_ in ALGOS:
        lab = fit(a_, data, DEFAULTS.get(a_, 5), DB_EPS, DB_MS)
        s_, d_, c_ = scores(lab)
        rows.append({"Algoritma": a_, "Jumlah geng": len(set(lab) - {-1}), "Noise": f"{np.mean(lab == -1):.0%}",
                     "Silhouette": round(s_, 3), "Davies-Bouldin": round(d_, 3), "Calinski-Harabasz": round(c_, 1)})
    cmp_ = pd.DataFrame(rows).sort_values("Silhouette", ascending=False)
    st.dataframe(cmp_, hide_index=True, **STRETCH)
    show(px.bar(cmp_, x="Algoritma", y="Silhouette", color="Algoritma", title="Silhouette tiap algoritma",
                text="Silhouette").update_traces(marker_line_color=INK, marker_line_width=1.5, textposition="outside"), 360)
    st.caption("DBSCAN dihitung tanpa titik noise (sebagian besar pelanggan jadi noise), jadi angkanya tidak sebanding dengan yang lain.")

# ---------------------------------------------------------------- anomali
with tabs[4]:
    cont = st.slider("Seberapa banyak yang dianggap nyeleneh", 0.01, 0.15, 0.05, 0.01, format="%.2f")
    iso = IsolationForest(n_estimators=200, contamination=cont, random_state=RS).fit(Xs)
    flag = np.where(iso.predict(Xs) == -1, "Nyeleneh", "Biasa")
    an = data.assign(Status=flag, Skor_Anomali=(-iso.decision_function(Xs)).round(3))
    t1, t2 = st.columns(2)
    with t1:
        show(px.scatter(an, x=I, y=S, color="Status", symbol="Status", title="Siapa yang paling beda dari kebanyakan",
                        color_discrete_map={"Biasa": MINT, "Nyeleneh": PINK}, hover_data=["CustomerID", U, "Gender"]).update_traces(
            marker=dict(size=11, line=dict(width=1.5, color=INK))), 380)
    with t2:
        show(px.histogram(an, x="Skor_Anomali", color="Status", nbins=20, title="Sebaran skor anomali",
                          color_discrete_map={"Biasa": MINT, "Nyeleneh": PINK}).update_traces(marker_line_color=INK, marker_line_width=1.2), 380)
    st.caption(f"{(flag == 'Nyeleneh').sum()} dari {len(an)} pelanggan ditandai.")
    st.dataframe(an[an.Status == "Nyeleneh"].sort_values("Skor_Anomali", ascending=False).drop(columns="Status"),
                 hide_index=True, **STRETCH)

# ---------------------------------------------------------------- coba
with tabs[5]:
    KK = DEFAULTS["K-Means"]
    km_lab = fit("K-Means", data, KK, DB_EPS, DB_MS)
    km_names = name_clusters(data, km_lab)
    cen = data.assign(c=km_lab).groupby("c")[NUM].mean()
    sc = StandardScaler().fit(data[NUM])
    km = KMeans(n_clusters=KK, random_state=RS, n_init=10).fit(sc.transform(data[NUM]))
    a, b = st.columns([2, 3])
    with a:
        st.subheader("Isi dulu ya")
        age = st.slider("Usia", 15, 80, 27)
        inc_in = st.slider("Pendapatan tahunan (k$)", 10, 150, 60)
        spd_in = st.slider("Skor belanja (1-100)", 1, 100, 70)
    pick = km.predict(sc.transform(pd.DataFrame([[age, inc_in, spd_in]], columns=NUM)))[0]
    pc = sc.inverse_transform(km.cluster_centers_)[pick]
    nm = km_names[int(((cen.values - pc) ** 2).sum(1).argmin())]
    face = next(v[1] for v in LEVEL.values() if v[0] == base_name(nm))
    with b:
        st.markdown(f'<div class="persona"><div class="face">{face}</div><h3>{nm}</h3>'
                    f'<p>{DESC.get(base_name(nm), "")}</p></div>', unsafe_allow_html=True)
        st.write("")
        base = px.scatter(data.assign(Geng=[km_names[x] for x in km_lab]), x=I, y=S, color="Geng", opacity=0.55,
                          title="Posisimu di peta", color_discrete_sequence=PAL)
        base.add_trace(go.Scatter(x=[inc_in], y=[spd_in], mode="markers+text", text=["kamu"], textposition="top center",
                                  marker=dict(symbol="star", size=24, color=BUTTER, line=dict(width=2, color=INK)), showlegend=False))
        show(base, 360)

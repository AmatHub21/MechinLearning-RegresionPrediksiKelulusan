import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("student-por.csv", sep=";")
st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon="🎓", layout="wide")

BATAS_LULUS = 10
WARNA = {"Lulus": "#2E86AB", "Tidak Lulus": "#E4572E"}
ANGGOTA = ["Julia Ananda (241011401610)", "Kartika Nazwa Sri Utami (241011401595)", "Rahmat Santoso (241011403248)"]  

# ==================================================
# DATA & MODEL
# ==================================================
@st.cache_data
def muat_data():
    d = pd.read_csv("student-por.csv", sep=";")
    d["gagal"] = (d["G3"] < BATAS_LULUS).astype(int)          # 1 = tidak lulus (kelas yang dicari)
    d["status"] = np.where(d["gagal"] == 1, "Tidak Lulus", "Lulus")
    return d

df = muat_data()
FITUR = [c for c in df.columns if c not in ("G3", "gagal", "status")]   # G3 dibuang (leakage)
KAT = df[FITUR].select_dtypes(exclude="number").columns.tolist()
NUM = [c for c in FITUR if c not in KAT]


def buat_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), KAT),
    ])


@st.cache_data
def bagi_data():
    return train_test_split(df[FITUR], df["gagal"], test_size=0.2, random_state=42, stratify=df["gagal"])


MODEL = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"clf__C": [0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [5, 9, 15]}),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42), {"clf__max_depth": [3, 5, 8]}),
    "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                      {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 8]}),
    "SVM": (SVC(probability=True, class_weight="balanced", random_state=42), {"clf__C": [0.5, 1, 5]}),
}


@st.cache_resource(show_spinner="Melatih dan men-tuning 5 model, tunggu sebentar...")
def latih_semua():
    X_tr, X_te, y_tr, y_te = bagi_data()
    baris, pipes, proba, cms = [], {}, {}, {}
    for nama, (clf, grid) in MODEL.items():
        pipe = Pipeline([("prep", buat_preprocessor()),
                         ("pca", PCA(n_components=0.95, random_state=42)),
                         ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=3, scoring="f1").fit(X_tr, y_tr)
        best = gs.best_estimator_
        p = best.predict_proba(X_te)[:, 1]
        pred = best.predict(X_te)
        baris.append({"Model": nama,
                      "Akurasi": accuracy_score(y_te, pred),
                      "Presisi": precision_score(y_te, pred, zero_division=0),
                      "Recall": recall_score(y_te, pred),
                      "F1": f1_score(y_te, pred),
                      "ROC-AUC": roc_auc_score(y_te, p),
                      "Parameter terbaik": str(gs.best_params_)})
        pipes[nama], proba[nama], cms[nama] = best, p, confusion_matrix(y_te, pred)
    tabel = pd.DataFrame(baris).sort_values("F1", ascending=False).reset_index(drop=True)
    return {"tabel": tabel, "pipes": pipes, "proba": proba, "cm": cms, "terbaik": tabel.loc[0, "Model"]}


@st.cache_data
def pentingnya_fitur(nama):
    """Faktor paling berpengaruh: seberapa turun ROC-AUC kalau satu fitur diacak (permutation importance)."""
    _, X_te, _, y_te = bagi_data()
    r = permutation_importance(latih_semua()["pipes"][nama], X_te, y_te,
                               scoring="roc_auc", n_repeats=10, random_state=42)
    return pd.Series(r.importances_mean, index=FITUR).sort_values(ascending=False).head(10)


@st.cache_data
def bandingkan_pca():
    X_tr, X_te, y_tr, y_te = bagi_data()
    out = []
    for nama, langkah in [("Tanpa PCA", []), ("Dengan PCA (95% varians)", [("pca", PCA(n_components=0.95, random_state=42))])]:
        pipe = Pipeline([("prep", buat_preprocessor())] + langkah +
                        [("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(X_tr, y_tr)
        out.append({"Skenario": nama,
                    "Jumlah fitur": pipe[:-1].transform(X_te).shape[1],
                    "F1": f1_score(y_te, pipe.predict(X_te)),
                    "ROC-AUC": roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])})
    return pd.DataFrame(out)


# ==================================================
# HALAMAN: PENGANTAR
# ==================================================
def beranda():
    hasil = latih_semua()
    terbaik = hasil["tabel"].iloc[0]
    st.title("Prediksi Kelulusan Siswa")
    st.caption("Implementasi Machine Learning berbasis web dengan Streamlit")
    st.markdown(
        "Website ini memaparkan seluruh tahapan proyek **prediksi siswa yang berisiko tidak lulus** pada dataset "
        "*Student Performance (mata pelajaran Portugis)*: mulai dari pengenalan data, eksplorasi, preprocessing, "
        "reduksi dimensi (PCA), perbandingan lima algoritma klasifikasi, hingga **prediksi langsung** yang bisa dicoba pengguna.")

    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric("Jumlah siswa", f"{len(df):,}")
    with c2.container(border=True):
        st.metric("Siswa tidak lulus", f"{df['gagal'].mean() * 100:.1f}%")
    with c3.container(border=True):
        st.metric("Model terbaik (F1)", terbaik["Model"])
    with c4.container(border=True):
        st.metric("ROC-AUC model terbaik", f"{terbaik['ROC-AUC']:.3f}")

    st.divider()
    st.header("Alur pengerjaan")
    a, b, c, d = st.columns(4)
    langkah = [
        (a, "1. Dataset", f"Karakteristik data: {len(df):,} baris, {df.shape[1] - 2} kolom, klasifikasi biner (lulus / tidak lulus)."),
        (b, "2. EDA & Preprocessing", "Menangani data hilang, data leakage, ketidakseimbangan kelas, encoding, dan scaling."),
        (c, "3. Reduksi PCA", "Fitur hasil encoding diringkas menjadi komponen utama yang menjaga 95% varians."),
        (d, "4. Modelling", "Lima algoritma dibandingkan, di-tuning, lalu dipakai untuk prediksi."),
    ]
    for kol, judul, isi in langkah:
        with kol.container(border=True, height=190):
            st.markdown(f"**{judul}**")
            st.write(isi)

    st.divider()
    st.header("Anggota Kelompok 3")
    for nama in ANGGOTA:
        st.write("•", nama)


def tentang_dataset():
    st.title("Tentang Dataset")
    st.markdown(
        "Dataset **Student Performance** dari UCI Machine Learning Repository berisi data siswa di dua sekolah "
        "di Portugal (GP dan MS): nilai, latar belakang keluarga, dan kebiasaan sehari-hari.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", len(df))
    c2.metric("Jumlah kolom asli", df.shape[1] - 2)
    c3.metric("Fitur numerik / kategorik", f"{len(NUM)} / {len(KAT)}")

    st.subheader("Target prediksi")
    st.info(f"Kolom **G3** adalah nilai akhir (0–20). Siswa dengan G3 < {BATAS_LULUS} dikategorikan **Tidak Lulus** "
            "(kelas 1, kelas yang ingin dideteksi), selebihnya **Lulus** (kelas 0).")

    st.subheader("Contoh data")
    st.dataframe(df.drop(columns=["gagal", "status"]).head(10), width="stretch")

    st.subheader("Ringkasan kolom")
    info = pd.DataFrame({"Tipe": df[FITUR].dtypes.astype(str),
                         "Nilai unik": df[FITUR].nunique(),
                         "Contoh": [", ".join(map(str, df[c].unique()[:3])) for c in FITUR]})
    st.dataframe(info, width="stretch")


def eda():
    st.title("Eksplorasi Data (EDA)")
    t1, t2, t3, t4, t5 = st.tabs(["Target", "Nilai G1–G3", "Faktor numerik", "Faktor kategorik", "Korelasi"])

    with t1:
        c1, c2 = st.columns(2)
        hitung = df["status"].value_counts().reset_index()
        c1.plotly_chart(px.pie(hitung, names="status", values="count", color="status",
                               color_discrete_map=WARNA, title="Proporsi kelulusan"), width="stretch")
        c2.plotly_chart(px.histogram(df, x="school", color="status", barmode="group",
                                     color_discrete_map=WARNA, title="Kelulusan per sekolah"), width="stretch")
        st.caption("Kelas tidak seimbang: siswa tidak lulus jauh lebih sedikit, sehingga F1 dan Recall lebih penting daripada akurasi.")

    with t2:
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(df, x="G3", color="status", nbins=20, color_discrete_map=WARNA,
                                     title="Distribusi nilai akhir (G3)"), width="stretch")
        c2.plotly_chart(px.scatter(df, x="G2", y="G3", color="status", color_discrete_map=WARNA,
                                   title="Hubungan G2 dan G3"), width="stretch")

    with t3:
        kol = st.selectbox("Pilih fitur numerik:", NUM, index=NUM.index("absences"))
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.box(df, x="status", y=kol, color="status", color_discrete_map=WARNA), width="stretch")
        c2.dataframe(df.groupby("status")[kol].describe().round(2), width="stretch")

    with t4:
        kol = st.selectbox("Pilih fitur kategorik:", KAT)
        rate = (df.groupby(kol)["gagal"].mean() * 100).round(1).reset_index()
        rate.columns = [kol, "Persen tidak lulus"]
        st.plotly_chart(px.bar(rate, x=kol, y="Persen tidak lulus", text="Persen tidak lulus",
                               title=f"Persentase tidak lulus berdasarkan {kol}"), width="stretch")

    with t5:
        kor = df[NUM + ["gagal"]].corr()["gagal"].drop("gagal").sort_values()
        st.plotly_chart(px.bar(kor, orientation="h", labels={"value": "Korelasi dengan tidak lulus", "index": "Fitur"},
                               title="Korelasi fitur numerik dengan status tidak lulus"), width="stretch")


# ==================================================
# HALAMAN: PENGOLAHAN & MODEL
# ==================================================
def preprocessing():
    st.title("Preprocessing")
    X_tr, X_te, y_tr, y_te = bagi_data()
    prep = buat_preprocessor().fit(X_tr)
    nama_enc = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

    c1, c2, c3 = st.columns(3)
    c1.metric("Data hilang", int(df[FITUR].isna().sum().sum()))
    c2.metric("Data duplikat", int(df.duplicated().sum()))
    c3.metric("Fitur setelah encoding", len(nama_enc))

    with st.container(border=True):
        st.subheader("1. Data leakage")
        st.write("Kolom **G3** dibuang dari fitur karena label kelulusan dibentuk langsung dari G3. "
                 "Kalau ikut dipakai, model hanya 'menyontek' dan akurasinya tidak bermakna.")
    with st.container(border=True):
        st.subheader("2. Ketidakseimbangan kelas")
        st.write(f"Siswa tidak lulus hanya {df['gagal'].mean() * 100:.1f}% dari data. Masalah ini ditangani dengan "
                 "`class_weight='balanced'` dan pembagian data bertingkat (stratified).")
    with st.container(border=True):
        st.subheader("3. Encoding kategorik")
        st.write(f"{len(KAT)} kolom kategorik diubah dengan One-Hot Encoding (kolom biner cukup 1 kolom).")
        st.dataframe(pd.DataFrame(prep.transform(X_tr.head(5)), columns=nama_enc).round(2), width="stretch")
    with st.container(border=True):
        st.subheader("4. Scaling")
        st.write("Fitur numerik distandarkan (StandardScaler) agar skalanya setara, penting untuk KNN, SVM, dan PCA.")
        pilih = ["age", "absences", "G1", "G2"]
        sebelum = X_tr[pilih].describe().loc[["mean", "std"]].round(2)
        sesudah = pd.DataFrame(prep.transform(X_tr), columns=nama_enc)[pilih].describe().loc[["mean", "std"]].round(2)
        a, b = st.columns(2)
        a.caption("Sebelum scaling")
        a.dataframe(sebelum, width="stretch")
        b.caption("Sesudah scaling")
        b.dataframe(sesudah, width="stretch")
    with st.container(border=True):
        st.subheader("5. Pembagian data")
        st.write(f"Data latih **{len(X_tr)}** baris (80%) dan data uji **{len(X_te)}** baris (20%), `random_state=42`.")


def pca_page():
    st.title("Reduksi Dimensi (PCA)")
    X_tr, X_te, y_tr, y_te = bagi_data()
    Z = buat_preprocessor().fit_transform(X_tr)
    pca = PCA().fit(Z)
    kum = np.cumsum(pca.explained_variance_ratio_) * 100
    n95 = int(np.argmax(kum >= 95)) + 1

    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur sebelum PCA", Z.shape[1])
    c2.metric("Komponen (95% varians)", n95)
    c3.metric("Fitur berkurang", f"{(1 - n95 / Z.shape[1]) * 100:.0f}%")

    fig = go.Figure(go.Scatter(x=list(range(1, len(kum) + 1)), y=kum, mode="lines+markers"))
    fig.add_hline(y=95, line_dash="dash", annotation_text="95%")
    fig.add_vline(x=n95, line_dash="dot")
    fig.update_layout(title="Varians kumulatif", xaxis_title="Jumlah komponen", yaxis_title="Varians (%)")
    st.plotly_chart(fig, width="stretch")

    p2 = PCA(n_components=2).fit_transform(Z)
    dp = pd.DataFrame({"PC1": p2[:, 0], "PC2": p2[:, 1], "status": np.where(y_tr == 1, "Tidak Lulus", "Lulus")})
    st.plotly_chart(px.scatter(dp, x="PC1", y="PC2", color="status", color_discrete_map=WARNA,
                               title="Sebaran data pada 2 komponen pertama"), width="stretch")

    st.subheader("Apakah PCA menurunkan kinerja?")
    st.dataframe(bandingkan_pca().round(3), width="stretch", hide_index=True)
    st.caption("Perbandingan memakai Logistic Regression pada data uji.")


def modelling():
    st.title("Modelling & Evaluasi")
    hasil = latih_semua()
    tabel = hasil["tabel"]
    _, _, _, y_te = bagi_data()

    st.subheader("Perbandingan lima model")
    st.dataframe(tabel.style.format({k: "{:.3f}" for k in ["Akurasi", "Presisi", "Recall", "F1", "ROC-AUC"]}),
                 width="stretch", hide_index=True)
    st.success(f"Model terbaik berdasarkan F1: **{hasil['terbaik']}**")

    lebar = tabel.melt(id_vars="Model", value_vars=["Akurasi", "Presisi", "Recall", "F1", "ROC-AUC"],
                       var_name="Metrik", value_name="Nilai")
    st.plotly_chart(px.bar(lebar, x="Model", y="Nilai", color="Metrik", barmode="group", title="Perbandingan metrik"),
                    width="stretch")

    c1, c2 = st.columns(2)
    fig = go.Figure()
    for nama, p in hasil["proba"].items():
        fpr, tpr, _ = roc_curve(y_te, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=nama))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Acak"))
    fig.update_layout(title="Kurva ROC", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    c1.plotly_chart(fig, width="stretch")

    with c2:
        pilih = st.selectbox("Confusion matrix untuk model:", tabel["Model"].tolist())
        cm = hasil["cm"][pilih]
        st.plotly_chart(px.imshow(cm, text_auto=True, x=["Lulus", "Tidak Lulus"], y=["Lulus", "Tidak Lulus"],
                                  labels=dict(x="Prediksi", y="Aktual"), color_continuous_scale="Blues"),
                        width="stretch")

    st.subheader(f"Faktor paling berpengaruh ({pilih})")
    imp = pentingnya_fitur(pilih)
    st.plotly_chart(px.bar(imp[::-1], orientation="h",
                           labels={"value": "Penurunan ROC-AUC saat fitur diacak", "index": "Fitur"}),
                    width="stretch")
    st.caption("Semakin besar nilainya, semakin penting fitur itu bagi model (permutation importance pada data uji).")


# ==================================================
# HALAMAN: PENERAPAN
# ==================================================
def prediksi_satu():
    st.title("Prediksi Satu Siswa")
    hasil = latih_semua()
    nama = st.selectbox("Pilih model:", hasil["tabel"]["Model"].tolist())
    model = hasil["pipes"][nama]
    ambang = st.slider("Ambang keputusan (siswa dianggap berisiko jika peluang tidak lulus ≥ ambang)",
                       0.1, 0.9, 0.5, 0.05,
                       help="Ambang lebih rendah = lebih banyak siswa terdeteksi berisiko (recall naik, presisi turun).")

    with st.form("form_prediksi"):
        st.caption("Isi data siswa. Nilai awal diambil dari median / modus dataset.")
        kolom = st.columns(3)
        nilai = {}
        for i, c in enumerate(FITUR):
            with kolom[i % 3]:
                if c in KAT:
                    opsi = sorted(df[c].unique())
                    nilai[c] = st.selectbox(c, opsi, index=opsi.index(df[c].mode()[0]))
                else:
                    nilai[c] = st.number_input(c, int(df[c].min()), int(df[c].max()), int(df[c].median()))
        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        p = float(model.predict_proba(pd.DataFrame([nilai])[FITUR])[0, 1])
        c1, c2 = st.columns([1, 1])
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                     title={"text": "Peluang tidak lulus"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#E4572E" if p >= ambang else "#2E86AB"},
                                            "threshold": {"line": {"color": "black", "width": 3}, "value": ambang * 100}}))
        c1.plotly_chart(fig, width="stretch")
        with c2:
            if p >= ambang:
                st.error("Siswa diprediksi **BERISIKO TIDAK LULUS**.")
                st.write("Saran: pendampingan belajar, pantau kehadiran, dan perhatikan nilai G1–G2.")
            else:
                st.success("Siswa diprediksi **LULUS**.")
                st.write("Pertahankan kebiasaan belajar dan kehadiran.")


def prediksi_massal():
    st.title("Prediksi Massal (CSV)")
    hasil = latih_semua()
    nama = st.selectbox("Pilih model:", hasil["tabel"]["Model"].tolist())
    model = hasil["pipes"][nama]
    ambang = st.slider("Ambang keputusan", 0.1, 0.9, 0.5, 0.05)

    st.download_button("Unduh contoh file CSV", df[FITUR].sample(20, random_state=1).to_csv(index=False).encode(),
                       "contoh_siswa.csv", "text/csv")
    file = st.file_uploader("Unggah file CSV siswa", type=["csv"])
    if file is None:
        return
    data = pd.read_csv(file, sep=None, engine="python")
    kurang = [c for c in FITUR if c not in data.columns]
    if kurang:
        st.error("Kolom berikut belum ada di file: " + ", ".join(kurang))
        return
    if data[FITUR].isna().any().any():
        st.error("Ada data kosong pada kolom fitur. Lengkapi dulu sebelum diprediksi.")
        return

    p = model.predict_proba(data[FITUR])[:, 1]
    out = data.copy()
    out["peluang_tidak_lulus"] = p.round(3)
    out["prediksi"] = np.where(p >= ambang, "Berisiko tidak lulus", "Lulus")
    c1, c2 = st.columns(2)
    c1.metric("Jumlah siswa", len(out))
    c2.metric("Diprediksi berisiko", int((p >= ambang).sum()))
    st.dataframe(out, width="stretch")
    st.download_button("Unduh hasil prediksi", out.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")


def kesimpulan():
    st.title("Kesimpulan & Saran")
    hasil = latih_semua()
    t = hasil["tabel"].iloc[0]
    st.subheader("Kesimpulan")
    st.write(f"Dari lima algoritma yang dibandingkan, **{t['Model']}** memberi hasil terbaik dengan F1 {t['F1']:.3f}, "
             f"recall {t['Recall']:.3f}, dan ROC-AUC {t['ROC-AUC']:.3f}. PCA berhasil meringkas fitur tanpa penurunan kinerja yang berarti, "
             "sehingga model lebih ringkas.")
    st.subheader("Saran")
    st.write("Pertama, tambahkan data dari mata pelajaran lain atau tahun ajaran berbeda agar model lebih general. "
             "Kedua, coba model lain seperti Gradient Boosting atau XGBoost dan atur ambang keputusan sesuai kebutuhan sekolah. "
             "Ketiga, uji model tanpa G1 dan G2 bila ingin memprediksi risiko lebih awal, sebelum nilai periode berjalan keluar.")


# ==================================================
# NAVIGASI
# ==================================================
HALAMAN = {
    "1. Pengantar": {
        "Beranda": beranda,
        "Tentang Dataset": tentang_dataset,
        "Eksplorasi Data (EDA)": eda,
    },
    "2. Pengolahan & Model": {
        "Preprocessing": preprocessing,
        "Reduksi Dimensi (PCA)": pca_page,
        "Modelling & Evaluasi": modelling,
    },
    "3. Penerapan": {
        "Prediksi Satu Siswa": prediksi_satu,
        "Prediksi Massal (CSV)": prediksi_massal,
        "Kesimpulan & Saran": kesimpulan,
    },
}

FUNGSI = {
    "Beranda": "Ringkasan proyek: jumlah siswa, persentase tidak lulus, model terbaik, dan alur pengerjaan.",
    "Tentang Dataset": "Penjelasan dataset Student Performance (UCI), target prediksi, contoh data, dan ringkasan kolom.",
    "Eksplorasi Data (EDA)": "Grafik untuk mengenali data: proporsi kelulusan, sebaran nilai G1-G3, faktor numerik, faktor kategorik, dan korelasi.",
    "Preprocessing": "Tahap menyiapkan data: cek data hilang, buang G3 (leakage), atasi kelas tidak seimbang, encoding, scaling, dan bagi data.",
    "Reduksi Dimensi (PCA)": "Meringkas fitur jadi beberapa komponen yang menjaga 95% varians, lalu dibandingkan kinerjanya dengan dan tanpa PCA.",
    "Modelling & Evaluasi": "Membandingkan lima algoritma (akurasi, presisi, recall, F1, ROC-AUC), kurva ROC, confusion matrix, dan faktor paling berpengaruh.",
    "Prediksi Satu Siswa": "Isi data satu siswa, lalu model memprediksi peluang tidak lulus beserta sarannya.",
    "Prediksi Massal (CSV)": "Unggah file CSV banyak siswa, model memprediksi semuanya sekaligus dan hasilnya bisa diunduh.",
    "Kesimpulan & Saran": "Kesimpulan hasil model terbaik dan saran pengembangan.",
}

st.title("🎓 Prediksi Kelulusan Siswa")
st.caption("Pilih kategori dan halaman di sidebar. Penjelasan singkat ada di atas, hasilnya di bawahnya.")

with st.expander("Anggota Kelompok 3", expanded=False):
    for a in ANGGOTA:
        st.write("•", a)

kategori = st.sidebar.radio("Kategori", list(HALAMAN))
nama = st.sidebar.selectbox("Pilih halaman", list(HALAMAN[kategori]))
st.sidebar.divider()
st.sidebar.caption("Tugas Machine Learning - Kelompok 3")

st.subheader(nama)
st.info("**Fungsi singkat:** " + FUNGSI.get(nama, "-"))
st.divider()
st.caption("Hasil:")

# judul bawaan tiap halaman dijadikan header supaya tidak dobel dengan judul utama
_judul_asli = st.title
st.title = st.header
HALAMAN[kategori][nama]()
st.title = _judul_asli
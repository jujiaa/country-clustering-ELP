import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Country Clustering", page_icon="🌍", layout="wide")

MODEL_PATH = Path(__file__).parent / "country_clustering_models.joblib"
FEATURES = [
    "child_mort", "exports", "health", "imports", "income",
    "inflation", "life_expec", "total_fer", "gdpp",
]
MODEL_NAMES = ["K-Means", "K-Medoids"]

st.title("🌍 Country Development Clustering")
st.write(
    "Aplikasi pengelompokan negara menggunakan K-Means dan K-Medoids "
    "berdasarkan dataset Country Data."
)


@st.cache_resource(show_spinner="Memuat model clustering...")
def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "country_clustering_models.joblib tidak ditemukan. "
            "Pastikan file model berada satu folder dengan app.py."
        )

    # K-Medoids pada artefak memakai jalur kelas sklearn_extra.
    # Paket kompatibilitas lokal menyediakan API predict yang diperlukan,
    # sehingga scikit-learn-extra tidak perlu dibangun pada Python 3.12.

    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "File model gagal dibuka. Pastikan file .joblib berasal dari notebook "
            "proyek ini dan versi scikit-learn sesuai requirements.txt. "
            f"Detail: {exc}"
        ) from exc

    if not isinstance(bundle, dict):
        raise TypeError("Isi file model bukan dictionary bundle yang valid.")

    required = {"transformer", "scaler", "models", "features", "metrics"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Bundle model tidak lengkap. Bagian yang hilang: {sorted(missing)}")

    if list(bundle["features"]) != FEATURES:
        raise ValueError(
            "Urutan/nama fitur model tidak sesuai dengan aplikasi. "
            f"Fitur pada model: {list(bundle['features'])}"
        )

    missing_models = set(MODEL_NAMES).difference(bundle["models"])
    if missing_models:
        raise ValueError(f"Model berikut tidak ada di bundle: {sorted(missing_models)}")

    # Validasi prediksi saat startup agar artefak rusak/inkompatibel diketahui lebih awal.
    for name in MODEL_NAMES:
        if not callable(getattr(bundle["models"][name], "predict", None)):
            raise TypeError(f"Model {name} tidak memiliki fungsi predict().")

    return bundle


try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.info(
        f"Versi Python aktif: {sys.version.split()[0]}. "
        "Gunakan Python 3.12 pada Advanced settings Streamlit Community Cloud "
        "dan pastikan seluruh folder sklearn_extra ikut diunggah."
    )
    st.stop()

transformer = bundle["transformer"]
scaler = bundle["scaler"]
models = bundle["models"]


def preprocess_data(dataframe: pd.DataFrame):
    transformed = transformer.transform(dataframe[FEATURES])
    return scaler.transform(transformed)


def get_metric_values(model_name):
    metrics = bundle.get("metrics", {}).get(model_name, {})
    return {
        "Silhouette Score": metrics.get("Silhouette Score", metrics.get("silhouette")),
        "Davies-Bouldin Index": metrics.get(
            "Davies-Bouldin Index", metrics.get("davies_bouldin")
        ),
        "Calinski-Harabasz Score": metrics.get(
            "Calinski-Harabasz Score", metrics.get("calinski_harabasz")
        ),
    }


def show_metrics(model_name):
    metrics = get_metric_values(model_name)
    cols = st.columns(3)
    items = [
        ("Silhouette Score", metrics["Silhouette Score"]),
        ("Davies-Bouldin Index", metrics["Davies-Bouldin Index"]),
        ("Calinski-Harabasz", metrics["Calinski-Harabasz Score"]),
    ]
    for col, (label, value) in zip(cols, items):
        col.metric(label, "Tidak tersedia" if value is None else f"{float(value):.4f}")


summary_cols = st.columns(2)
for col, name in zip(summary_cols, MODEL_NAMES):
    col.success(f"{name} tersedia | Jumlah cluster: {models[name].n_clusters}")

st.caption(f"Python {sys.version.split()[0]} | scikit-learn {__import__('sklearn').__version__}")

tab1, tab2, tab3 = st.tabs([
    "Prediksi satu negara", "Prediksi banyak negara (CSV)", "Informasi dan evaluasi model"
])

input_specs = [
    ("child_mort", "Child mortality"),
    ("exports", "Exports (% GDP)"),
    ("health", "Health (% GDP)"),
    ("imports", "Imports (% GDP)"),
    ("income", "Income per capita"),
    ("inflation", "Inflation (%)"),
    ("life_expec", "Life expectancy (years)"),
    ("total_fer", "Total fertility"),
    ("gdpp", "GDP per capita"),
]

with tab1:
    st.subheader("Prediksi cluster untuk satu negara")
    selected_model = st.selectbox("Pilih algoritma", MODEL_NAMES, key="single_model")
    st.caption("Masukkan sembilan indikator negara dengan satuan yang sama seperti dataset Country Data.")
    with st.form("single_country_form"):
        columns = st.columns(3)
        values = {}
        for i, (feature, label) in enumerate(input_specs):
            with columns[i % 3]:
                values[feature] = st.number_input(
                    label, min_value=0.0, value=0.0, step=0.1,
                    format="%.3f", key=f"single_{feature}"
                )
        submitted = st.form_submit_button("Prediksi cluster", type="primary")

    if submitted:
        row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
        try:
            scaled = preprocess_data(row)
            prediction = int(models[selected_model].predict(scaled)[0])
            st.success(f"Hasil {selected_model}: Cluster {prediction}")
            st.info(
                "Nomor cluster adalah label matematis, bukan peringkat negara. "
                "Lihat profil rata-rata indikator setiap cluster untuk memahami karakteristiknya."
            )
            st.write(f"Evaluasi {selected_model} pada data notebook:")
            show_metrics(selected_model)
        except Exception as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")

with tab2:
    st.subheader("Prediksi cluster untuk banyak negara")
    selected_model_csv = st.selectbox(
        "Pilih algoritma untuk prediksi CSV", MODEL_NAMES, key="csv_model"
    )
    st.write(
        "CSV harus memiliki sembilan kolom fitur dengan nama persis seperti daftar berikut. "
        "Kolom `country` boleh disertakan dan akan dipertahankan."
    )
    st.code(", ".join(FEATURES))
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"], key="country_csv")

    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in input_df.columns]
            if missing:
                st.error(f"Kolom fitur berikut tidak ditemukan: {missing}")
            elif input_df.empty:
                st.error("File CSV tidak memiliki baris data.")
            else:
                model_input = input_df[FEATURES].copy()
                for col in FEATURES:
                    model_input[col] = pd.to_numeric(model_input[col], errors="coerce")
                if model_input.isna().any().any():
                    bad_cols = model_input.columns[model_input.isna().any()].tolist()
                    st.error(f"Ada nilai kosong atau non-numerik pada kolom: {bad_cols}.")
                elif (model_input < 0).any().any():
                    st.error("Nilai fitur tidak boleh negatif untuk dataset ini.")
                else:
                    scaled = preprocess_data(model_input)
                    result = input_df.copy()
                    result["cluster"] = models[selected_model_csv].predict(scaled).astype(int)
                    st.success(f"Prediksi {selected_model_csv} selesai untuk {len(result)} baris.")
                    st.dataframe(result, use_container_width=True)
                    st.download_button(
                        "Unduh hasil prediksi CSV",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name=f"hasil_clustering_{selected_model_csv.lower().replace('-', '_')}.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"CSV gagal diproses: {exc}")

with tab3:
    st.subheader("Informasi dan evaluasi model")
    st.write("### Perbandingan evaluasi")
    comparison_rows = []
    for name in MODEL_NAMES:
        metric_values = get_metric_values(name)
        comparison_rows.append({
            "Algoritma": name,
            "Silhouette Score": metric_values["Silhouette Score"],
            "Davies-Bouldin Index": metric_values["Davies-Bouldin Index"],
            "Calinski-Harabasz Score": metric_values["Calinski-Harabasz Score"],
        })
    comparison_df = pd.DataFrame(comparison_rows).set_index("Algoritma")
    st.dataframe(comparison_df.round(4), use_container_width=True)
    st.caption(
        "Silhouette dan Calinski-Harabasz: semakin tinggi semakin baik. "
        "Davies-Bouldin: semakin rendah semakin baik. Pastikan metode evaluasi "
        "konsisten ketika membandingkan kedua algoritma."
    )

    st.divider()
    st.write("### Detail algoritma")
    detail_cols = st.columns(2)
    for col, name in zip(detail_cols, MODEL_NAMES):
        with col:
            st.markdown(f"**{name}**")
            st.write(f"Jumlah cluster: {models[name].n_clusters}")
            params = bundle.get("model_parameters", {}).get(name)
            if params:
                st.json(params)

    st.divider()
    st.write("### Fitur dan preprocessing")
    st.write(FEATURES)
    st.write(
        "**Preprocessing:** PowerTransformer metode Yeo-Johnson, dilanjutkan "
        "StandardScaler. Objek preprocessing berasal dari training dan tidak di-fit ulang "
        "pada data baru."
    )

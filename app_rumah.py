import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Valuasi Properti Jabodetabek",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS untuk menghilangkan kesan template bawaan & membuat tampilan bersih ala aplikasi properti/analitik
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    /* Sembunyikan dekorasi & footer bawaan Streamlit */
    #MainMenu {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    footer {visibility: hidden;}

    /* Header Banner */
    .top-bar {
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 1.1rem;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .app-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .app-subtitle {
        font-size: 0.9rem;
        color: #64748b;
        margin: 0.25rem 0 0 0;
    }
    .badge-group {
        font-size: 0.78rem;
        font-weight: 600;
        color: #1e3a8a;
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        padding: 0.35rem 0.75rem;
        border-radius: 6px;
    }

    /* Card Hasil Valuasi Utama */
    .result-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }
    .hero-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .hero-price {
        font-size: 2.15rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin-top: 0.4rem;
    }

    /* Segmen Pill */
    .segmen-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
        vertical-align: middle;
    }
    .seg-ekonomis { background-color: #dcfce7; color: #166534; }
    .seg-menengah { background-color: #fef3c7; color: #92400e; }
    .seg-mewah    { background-color: #fee2e2; color: #991b1b; }

    /* Sub-cards metrik */
    .mini-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
    }
    .mini-label {
        font-size: 0.78rem;
        color: #64748b;
        margin-bottom: 0.2rem;
    }
    .mini-val {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Section Header */
    .section-head {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.75rem;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #f1f5f9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model_harga_rumah_2026.joblib")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


@st.cache_data
def load_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "jabodetabek_house_price.csv")
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    df["city_clean"] = df["city"].astype(str).str.strip()
    df = df[(df["price_in_rp"] >= 100_000_000) & (df["price_in_rp"] <= 30_000_000_000)].copy()
    df["harga_per_m2_tanah"] = df["price_in_rp"] / df["land_size_m2"].replace(0, np.nan)
    return df


artifacts = load_models()
df_ref = load_dataset()

# Header bersih tanpa emoji berlebihan
st.markdown(
    """
    <div class="top-bar">
        <div>
            <h1 class="app-title">Valuasi & Segmentasi Properti Jabodetabek</h1>
            <p class="app-subtitle">Estimasi harga pasar wajar dan klasifikasi segmen hunian berbasis Random Forest (CRISP-DM)</p>
        </div>
        <div class="badge-group">Kelompok 1 &bull; Sains Data UPGRISBA</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifacts is None:
    st.error(
        "Artefak model `model_harga_rumah_2026.joblib` tidak ditemukan di direktori aplikasi. "
        "Jalankan skrip pelatihan terlebih dahulu."
    )
    st.stop()

model_reg = artifacts["model_regresi"]
model_clf = artifacts["model_klasifikasi"]

tab_kalkulator, tab_data, tab_tim = st.tabs([
    "Kalkulator Valuasi",
    "Eksplorasi Pasar Jabodetabek",
    "Metodologi & Tim",
])

with tab_kalkulator:
    col_form, col_spacer, col_output = st.columns([1.05, 0.06, 1.25])

    with col_form:
        st.markdown('<div class="section-head">Spesifikasi Unit Properti</div>', unsafe_allow_html=True)

        with st.container(border=True):
            kota_opsi = [
                "Bogor", "Tangerang", "Bekasi", "Depok",
                "Jakarta Selatan", "Jakarta Barat", "Jakarta Utara", "Jakarta Timur", "Jakarta Pusat"
            ]
            city = st.selectbox("Lokasi Kota / Kabupaten", kota_opsi, index=0)

            r1c1, r1c2 = st.columns(2)
            land_size = r1c1.number_input("Luas Tanah (m²)", min_value=15, max_value=5000, value=90, step=5)
            building_size = r1c2.number_input("Luas Bangunan (m²)", min_value=15, max_value=4000, value=70, step=5)

            r2c1, r2c2, r2c3 = st.columns(3)
            bedrooms = r2c1.number_input("Kamar Tidur", min_value=1, max_value=15, value=3, step=1)
            bathrooms = r2c2.number_input("Kamar Mandi", min_value=1, max_value=15, value=2, step=1)
            floors = r2c3.number_input("Jumlah Lantai", min_value=1, max_value=5, value=1, step=1)

            r3c1, r3c2 = st.columns(2)
            certificate = r3c1.selectbox(
                "Sertifikat",
                [
                    "shm - sertifikat hak milik",
                    "hgb - hak guna bangunan",
                    "lainnya (ppjb,girik,adat,dll)",
                    "hp - hak pakai",
                ],
                index=0,
            )
            property_condition = r3c2.selectbox(
                "Kondisi Bangunan",
                ["bagus", "baru", "bagus sekali", "sudah renovasi", "butuh renovasi"],
                index=0,
            )

            with st.expander("Spesifikasi Tambahan (Listrik, Parkir, ART, Perabot)"):
                e1, e2 = st.columns(2)
                electricity_watt = e1.selectbox(
                    "Daya Listrik (Watt)",
                    [450, 900, 1300, 2200, 3500, 4400, 5500, 6600, 7700, 10600, 13200, 16500, 23000],
                    index=3,
                )
                furnishing = e2.selectbox(
                    "Perabot (Furnishing)",
                    ["unfurnished", "semi furnished", "furnished", "baru"],
                    index=0,
                )

                e3, e4, e5, e6 = st.columns(4)
                carports = e3.number_input("Carport", min_value=0, max_value=15, value=1, step=1)
                garages = e4.number_input("Garasi", min_value=0, max_value=15, value=0, step=1)
                maid_bedrooms = e5.number_input("K. ART", min_value=0, max_value=10, value=0, step=1)
                maid_bathrooms = e6.number_input("KM. ART", min_value=0, max_value=10, value=0, step=1)

    # Kalkulasi prediksi
    rasio_bt = round(np.clip(building_size / land_size, 0.1, 5.0), 3)
    total_kamar = bedrooms + maid_bedrooms

    input_df = pd.DataFrame([{
        "bedrooms": float(bedrooms),
        "bathrooms": float(bathrooms),
        "land_size_m2": float(land_size),
        "building_size_m2": float(building_size),
        "carports": float(carports),
        "maid_bedrooms": float(maid_bedrooms),
        "maid_bathrooms": float(maid_bathrooms),
        "floors": float(floors),
        "garages": float(garages),
        "electricity_watt": float(electricity_watt),
        "rasio_bangunan_tanah": rasio_bt,
        "total_kamar": float(total_kamar),
        "city": city,
        "certificate": certificate,
        "property_condition": property_condition,
        "furnishing": furnishing,
    }])

    pred_harga_rp = float(np.expm1(model_reg.predict(input_df))[0])
    pred_segmen = str(model_clf.predict(input_df)[0])
    proba_kelas = model_clf.predict_proba(input_df)[0]
    kelas_names = list(model_clf.classes_)
    harga_per_m2_est = pred_harga_rp / land_size

    seg_css = {
        "Ekonomis": "seg-ekonomis",
        "Menengah": "seg-menengah",
        "Mewah": "seg-mewah",
    }.get(pred_segmen, "seg-menengah")

    with col_output:
        st.markdown('<div class="section-head">Hasil Estimasi Valuasi</div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="result-hero">
                <div class="hero-label">Taksiran Nilai Pasar Wajar &bull; {city}</div>
                <div class="hero-price">
                    Rp {pred_harga_rp:,.0f}
                    <span class="segmen-badge {seg_css}">Segmen {pred_segmen}</span>
                </div>
                <div class="hero-sub">
                    Setara <strong>Rp {pred_harga_rp / 1e9:,.2f} Miliar</strong> &bull;
                    Tingkat keyakinan klasifikasi <strong>{max(proba_kelas)*100:.1f}%</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">Valuasi Tanah / m²</div>'
                f'<div class="mini-val">Rp {harga_per_m2_est / 1e6:,.2f} Jt</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">Rasio Bangunan/Tanah</div>'
                f'<div class="mini-val">{rasio_bt:.2f}x</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">Kapasitas Kamar</div>'
                f'<div class="mini-val">{total_kamar} Kamar</div></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        c_prob, c_comp = st.columns([1, 1.1])

        with c_prob:
            with st.container(border=True):
                st.markdown("**Distribusi Probabilitas Kelas**")
                prob_df = pd.DataFrame({
                    "Segmen": kelas_names,
                    "Probabilitas (%)": np.round(proba_kelas * 100, 1),
                }).set_index("Segmen")
                st.bar_chart(prob_df, height=195, color="#1e3a8a")

        with c_comp:
            with st.container(border=True):
                st.markdown(f"**Benchmark Wilayah {city}**")
                if df_ref is not None:
                    kota_data = df_ref[df_ref["city_clean"] == city]
                    if len(kota_data) > 0:
                        med_kota = kota_data["price_in_rp"].median()
                        med_m2 = kota_data["harga_per_m2_tanah"].median()
                        diff_pct = ((pred_harga_rp - med_kota) / med_kota) * 100
                        arah = "di atas" if diff_pct >= 0 else "di bawah"

                        st.markdown(
                            f"""
                            - Sampel pasar tercatat: **{len(kota_data)} unit**
                            - Median harga {city}: **Rp {med_kota / 1e9:,.2f} M**
                            - Median tanah/m²: **Rp {med_m2 / 1e6:,.2f} Jt**
                            - Posisi unit ini: **{abs(diff_pct):.1f}% {arah}** median kota
                            """
                        )
                else:
                    st.caption("File dataset CSV tidak ditemukan untuk benchmark wilayah.")

with tab_data:
    st.markdown('<div class="section-head">Ringkasan Data Pasar Properti Jabodetabek</div>', unsafe_allow_html=True)
    if df_ref is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Populasi Data Bersih", f"{len(df_ref):,} Unit")
        k2.metric("Cakupan Wilayah", f"{df_ref['city_clean'].nunique()} Kota/Kab")
        k3.metric("Median Harga Regional", f"Rp {df_ref['price_in_rp'].median() / 1e9:,.2f} M")
        k4.metric("Median Luas Tanah", f"{df_ref['land_size_m2'].median():.0f} m²")

        st.write("")
        ch1, ch2 = st.columns(2)
        with ch1:
            with st.container(border=True):
                st.markdown("**Median Harga Rumah per Kota (Juta Rp)**")
                med_city = (
                    df_ref.groupby("city_clean")["price_in_rp"]
                    .median()
                    .div(1e6)
                    .sort_values(ascending=False)
                    .rename("Juta Rp")
                )
                st.bar_chart(med_city, color="#0f172a")

        with ch2:
            with st.container(border=True):
                st.markdown("**Median Harga Tanah per m² per Kota (Juta Rp)**")
                med_m2_city = (
                    df_ref.groupby("city_clean")["harga_per_m2_tanah"]
                    .median()
                    .div(1e6)
                    .sort_values(ascending=False)
                    .rename("Juta Rp/m²")
                )
                st.bar_chart(med_m2_city, color="#334155")
    else:
        st.warning("Letakkan `jabodetabek_house_price.csv` di folder yang sama untuk melihat statistik pasar.")

with tab_tim:
    st.markdown('<div class="section-head">Dokumentasi Model & Tim Penyusun</div>', unsafe_allow_html=True)
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        with st.container(border=True):
            st.markdown("**Arsitektur & Performa Model**")
            st.markdown(
                """
                - **Metodologi:** CRISP-DM (Fase 1 s.d. Fase 6)
                - **Model Regresi:** Random Forest Regressor (`n_estimators=150`, `max_depth=14`, target `log1p`)
                  - Koefisien Determinasi ($R^2$): **0.8761**
                  - Mean Absolute Error (MAE): **Rp 656,5 Juta**
                - **Model Klasifikasi:** Random Forest Classifier (`n_estimators=150`, `max_depth=14`)
                  - Akurasi Uji: **89,68%** | Macro ROC-AUC: **0.9732**
                - **Batasan Segmen:**
                  - *Ekonomis:* < Rp 1 Miliar
                  - *Menengah:* Rp 1 Miliar – Rp 3 Miliar
                  - *Mewah:* > Rp 3 Miliar
                """
            )
    with col_m2:
        with st.container(border=True):
            st.markdown("**Tim Peneliti — Sains Data (UPGRISBA)**")
            st.markdown(
                """
                1. **M. Thoriq Al Habib** — `2501160002`
                2. **Siti Nurhaliza** — `2501160006`
                3. **M. Hagil Ramdan** — `2501160012`
                """
            )
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Ar-Ge Hibe Kabul Tahmini",
    page_icon="📊",
    layout="centered",
)

@st.cache_resource
def model_hazirla():
    csv_path = Path(__file__).parent / "grant_predictions_extended.csv"
    df = pd.read_csv(csv_path)

    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    X = df.drop("Grant_Status", axis=1).astype(float)
    y = df["Grant_Status"].astype(int)

    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=1)),
        ("adaboost", AdaBoostClassifier(n_estimators=100, random_state=42)),
    ])
    pipeline = CalibratedClassifierCV(base_pipeline, method="sigmoid", cv=5)
    pipeline.fit(X, y)
    return pipeline, list(X.columns)

pipeline, feature_columns = model_hazirla()

st.title("Ar-Ge Proje Hibe Kabul Durumu Tahmin Uygulaması")
st.caption("Model: LDA (1 Bileşen) + AdaBoost (100) [Kalibreli] | 15 Katlı CV F1: 0.6602 ± 0.0262")
st.subheader("Proje ve Ekip Bilgileri")

col1, col2 = st.columns(2)
with col1:
    budget = st.number_input("Toplam Bütçe (Budget)", min_value=0.0, value=400000.0, step=10000.0)
    team_size = st.number_input("Ekip Büyüklüğü (Team_Size)", min_value=1, max_value=100, value=6, step=1)
    past_grants = st.number_input("Geçmiş Başarılı Hibe (Past_Grants)", min_value=0, max_value=50, value=4, step=1)
    pub_count = st.number_input("Yayın Sayısı (Pub_Count)", min_value=0, max_value=500, value=15, step=1)

with col2:
    duration_months = st.selectbox("Proje Süresi - Ay (Duration_Months)", options=[12, 24, 36], index=1)
    collaboration_text = st.selectbox("Sanayi İş Birliği (Collaboration_Industry)", options=["Yok (0)", "Var (1)"])
    research_field = st.selectbox("Araştırma Alanı (Research_Field)", options=["AI", "Biotech", "Energy", "Materials"])

collaboration_industry = 1 if "Var" in collaboration_text else 0
budget_per_month = budget / duration_months
pub_per_researcher = pub_count / team_size

if st.button("Hibe Durumunu Tahmin Et", type="primary"):
    girdi = {
        "Budget": budget,
        "Team_Size": team_size,
        "Past_Grants": past_grants,
        "Pub_Count": pub_count,
        "Duration_Months": duration_months,
        "Budget_Per_Month": budget_per_month,
        "Pub_Per_Researcher": pub_per_researcher,
        "Collaboration_Industry": collaboration_industry,
        "Research_Field_Biotech": 1 if research_field == "Biotech" else 0,
        "Research_Field_Energy": 1 if research_field == "Energy" else 0,
        "Research_Field_Materials": 1 if research_field == "Materials" else 0,
    }
    input_df = pd.DataFrame([girdi]).reindex(columns=feature_columns, fill_value=0.0)

    fitted_pipe = pipeline.calibrated_classifiers_[0].estimator
    scaled_val = fitted_pipe.named_steps["scaler"].transform(input_df)
    ld1_val = fitted_pipe.named_steps["lda"].transform(scaled_val)[0][0]
    pred = int(pipeline.predict(input_df)[0])
    prob_kabul = float(pipeline.predict_proba(input_df)[0][1])

    st.divider()
    if pred == 1:
        st.success("Tahmin Sonucu: **KABUL (1)**")
    else:
        st.error("Tahmin Sonucu: **RED (0)**")

    st.metric(label="Kabul Olasılığı", value=f"%{prob_kabul * 100:.2f}")
    st.caption(f"LDA Dönüşümü Sonrası Bileşen (LD1) Değeri: {ld1_val:.4f}")

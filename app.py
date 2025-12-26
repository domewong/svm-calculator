import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import shap

# ======================
# 路径：与本 app.py 同目录
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
BG_PATH = os.path.join(BASE_DIR, "shap_background.pkl")

FEATURE_COLS = ["Age", "PaO2", "PF_ratio", "pneumonia", "ISS"]

@st.cache_resource
def load_assets():
    for p in [MODEL_PATH, SCALER_PATH, BG_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(BG_PATH, "rb") as f:
        bg = pickle.load(f)

    # KernelExplainer: 传一个“输出概率”的函数
    def predict_proba_np(X_np):
        X_df = pd.DataFrame(X_np, columns=FEATURE_COLS)
        return model.predict_proba(X_df)[:, 1]

    explainer = shap.KernelExplainer(predict_proba_np, bg, link="logit")
    return model, scaler, explainer

# ======================
# 页面
# ======================
st.set_page_config(page_title="SVM RF Calculator", layout="wide")
st.title("Respiratory Failure Risk Calculator (SVM)")
st.caption("Input clinical values → output predicted risk and single-case SHAP explanation.")

model, scaler, explainer = load_assets()

# ---- Sidebar 输入 ----
st.sidebar.header("Input features")
age = st.sidebar.number_input("Age", min_value=0.0, max_value=120.0, value=60.0, step=1.0)
pao2 = st.sidebar.number_input("PaO2", min_value=0.0, max_value=300.0, value=80.0, step=1.0)
pf = st.sidebar.number_input("PF_ratio", min_value=0.0, max_value=800.0, value=250.0, step=1.0)
pneu = st.sidebar.selectbox("pneumonia (0/1)", [0, 1], index=1)
iss = st.sidebar.number_input("ISS", min_value=0.0, max_value=100.0, value=25.0, step=1.0)

pt = st.sidebar.slider("Decision threshold (pt)", min_value=0.05, max_value=0.95, value=0.40, step=0.01)

# ---- 组装数据 ----
X_raw = pd.DataFrame([[age, pao2, pf, pneu, iss]], columns=FEATURE_COLS)
X_scaled = scaler.transform(X_raw)
X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS)

prob = float(model.predict_proba(X_scaled_df)[0, 1])
pred = int(prob >= pt)

# ---- 输出区 ----
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Prediction")
    st.metric("Predicted risk (probability)", f"{prob:.3f}")
    st.write(f"Decision (pt={pt:.2f}): **{'High risk' if pred==1 else 'Low risk'}**")
    st.write("Raw input:")
    st.dataframe(X_raw)

with col2:
    st.subheader("Single-case SHAP (waterfall)")
    # shap_values: (1, n_features)
    shap_values = explainer.shap_values(X_scaled_df.values, nsamples=200)
    base_value = explainer.expected_value

    # 画图：waterfall（matplotlib）
    shap_exp = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=X_raw.iloc[0].values,  # 显示真实临床数值
        feature_names=FEATURE_COLS
    )

    import matplotlib.pyplot as plt
    fig = plt.figure()
    shap.plots.waterfall(shap_exp, show=False)
    st.pyplot(fig, clear_figure=True)

st.divider()
st.info("Tip: If the page is blank, check terminal logs. Most common cause: app.py empty or required pkl missing.")

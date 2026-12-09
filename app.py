"""Shop Smart: purchase-intent predictor (Streamlit app)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "shop_smart_model.joblib"
ID_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PRESETS = {
    "Casual browser (low intent)": dict(
        Administrative=0, Administrative_Duration=0.0, Informational=0, Informational_Duration=0.0,
        ProductRelated=3, ProductRelated_Duration=60.0, BounceRates=0.10, ExitRates=0.15,
        PageValues=0.0, SpecialDay=0.0, Month="Feb", OperatingSystems=2, Browser=2, Region=1,
        TrafficType=2, VisitorType="Returning_Visitor", Weekend=False),
    "Engaged shopper (high intent)": dict(
        Administrative=4, Administrative_Duration=120.0, Informational=1, Informational_Duration=40.0,
        ProductRelated=45, ProductRelated_Duration=1800.0, BounceRates=0.005, ExitRates=0.015,
        PageValues=35.0, SpecialDay=0.0, Month="Nov", OperatingSystems=2, Browser=2, Region=1,
        TrafficType=2, VisitorType="New_Visitor", Weekend=False),
}


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[k] = v


st.set_page_config(page_title="Shop Smart: Purchase Intent", page_icon="🛒", layout="wide")
st.title("🛒 Shop Smart: Purchase Intent Predictor")
st.caption("Enter a browsing session and the model estimates how likely it is to end in a purchase. "
           "Trained on 12,205 e-commerce sessions (tuned XGBoost, test ROC-AUC ≈ 0.94).")

artifact = load_artifact()
model, threshold = artifact["model"], artifact["threshold"]

if "init" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()
    st.session_state["init"] = True

st.selectbox("Load an example session", list(PRESETS), key="preset", on_change=apply_preset)

left, mid, right = st.columns(3)
with left:
    st.subheader("Pages viewed")
    st.number_input("Administrative pages", 0, 30, key="Administrative")
    st.number_input("Administrative time (sec)", 0.0, 4000.0, step=10.0, key="Administrative_Duration")
    st.number_input("Informational pages", 0, 30, key="Informational")
    st.number_input("Informational time (sec)", 0.0, 3000.0, step=10.0, key="Informational_Duration")
    st.number_input("Product pages", 0, 750, key="ProductRelated")
    st.number_input("Product time (sec)", 0.0, 70000.0, step=30.0, key="ProductRelated_Duration")
with mid:
    st.subheader("Behaviour signals")
    st.slider("Bounce rate", 0.0, 0.2, step=0.005, key="BounceRates",
              help="Share of visitors to the pages who leave after viewing only one page.")
    st.slider("Exit rate", 0.0, 0.2, step=0.005, key="ExitRates",
              help="Share of views of the pages that were the last in a session.")
    st.number_input("Page value", 0.0, 400.0, step=1.0, key="PageValues",
                    help="Average value of pages visited before a purchase (Google Analytics).")
    st.slider("Closeness to a special day", 0.0, 1.0, step=0.2, key="SpecialDay",
              help="1.0 = session is on a special day such as Valentine's Day.")
with right:
    st.subheader("Visitor and context")
    st.selectbox("Month", MONTHS, key="Month")
    st.selectbox("Visitor type", ["Returning_Visitor", "New_Visitor", "Other"], key="VisitorType")
    st.checkbox("Weekend", key="Weekend")
    st.selectbox("Operating system (code)", list(range(1, 9)), key="OperatingSystems")
    st.selectbox("Browser (code)", list(range(1, 14)), key="Browser")
    st.selectbox("Region (code)", list(range(1, 10)), key="Region")
    st.selectbox("Traffic type (code)", list(range(1, 21)), key="TrafficType")

if st.button("Predict purchase probability", type="primary"):
    session = {c: st.session_state[c] for c in artifact["feature_columns"]}
    row = pd.DataFrame([session])[artifact["feature_columns"]]
    row["Weekend"] = row["Weekend"].astype(int)
    row[ID_COLS] = row[ID_COLS].astype(str)

    prob = float(model.predict_proba(row)[:, 1][0])
    likely = prob >= threshold

    c1, c2, c3 = st.columns(3)
    c1.metric("Purchase probability", f"{prob:.1%}")
    c2.metric("Decision threshold", f"{threshold:.2f}")
    c3.metric("Prediction", "Likely buyer" if likely else "Unlikely buyer")
    st.progress(min(max(prob, 0.0), 1.0))

    if likely:
        st.success("High-intent session. Worth a nudge such as a chat prompt, a small offer or a retargeting flag.")
    else:
        st.info("Low-intent session. A costly incentive is probably not worth it here.")

    try:
        import shap
        pre, clf = model.named_steps["preprocess"], model.named_steps["model"]
        names = pre.get_feature_names_out()
        X_t = pd.DataFrame(pre.transform(row), columns=names)
        sv = pd.Series(shap.TreeExplainer(clf).shap_values(X_t)[0], index=names)
        top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(6)
        st.subheader("What pushed this prediction")
        st.caption("SHAP values for this session (positive = raises purchase probability).")
        st.bar_chart(top.rename("Effect on prediction").sort_values())
    except Exception:
        pass

with st.expander("About this model"):
    st.markdown(
        "- **Data:** 12,330 sessions (125 duplicates removed), 15.6% ended in a purchase.\n"
        "- **Model:** XGBoost in a scikit-learn pipeline, tuned with randomized search and 5-fold CV.\n"
        "- **Decision threshold:** chosen from out-of-fold training predictions to maximise F1.\n"
        "- **Limitations:** single dataset, probabilities not calibrated, category codes (browser, region, etc.) are anonymised."
    )

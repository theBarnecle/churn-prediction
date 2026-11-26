"""
app.py - Web app for the churn model.

Run from the project folder (after training):
    streamlit run app.py

Fill in a customer's details on the left; the app shows how likely that
customer is to leave, and suggests an action.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "churn_model.joblib"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return joblib.load(MODEL_FILE)


if not MODEL_FILE.exists():
    st.error("Model not found. Run `python src/train.py` first.")
    st.stop()

bundle = load_model()
pipeline = bundle["pipeline"]

st.title("📉 Customer Churn Predictor")
st.write(
    "Predicts whether a telecom customer is likely to **leave (churn)**, "
    f"using a **{bundle['model_name']}** model trained on 7,043 customers."
)

# ---------------------------------------------------------------------------
# Input form (sidebar)
# ---------------------------------------------------------------------------
yes_no = ["No", "Yes"]
sb = st.sidebar
sb.header("Customer details")

sb.subheader("Account")
tenure = sb.slider("Tenure (months with company)", 0, 72, 12)
contract = sb.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = sb.selectbox("Paperless billing", yes_no, index=1)
payment = sb.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
monthly = sb.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=1.0)
total = sb.number_input("Total charges so far ($)", 0.0, 10000.0, float(monthly * tenure), step=10.0)

sb.subheader("Personal")
gender = sb.selectbox("Gender", ["Female", "Male"])
senior = sb.selectbox("Senior citizen", yes_no)
partner = sb.selectbox("Has partner", yes_no)
dependents = sb.selectbox("Has dependents", yes_no)

sb.subheader("Services")
phone = sb.selectbox("Phone service", yes_no, index=1)
multiple = sb.selectbox(
    "Multiple lines", ["No phone service"] if phone == "No" else ["No", "Yes"]
)
internet = sb.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=1)

no_net = internet == "No"
net_opts = ["No internet service"] if no_net else ["No", "Yes"]
security = sb.selectbox("Online security", net_opts)
backup = sb.selectbox("Online backup", net_opts)
protection = sb.selectbox("Device protection", net_opts)
support = sb.selectbox("Tech support", net_opts)
tv = sb.selectbox("Streaming TV", net_opts)
movies = sb.selectbox("Streaming movies", net_opts)

# Column names must match the training data exactly.
customer = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
    "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
    "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
}])

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
prob = pipeline.predict_proba(customer)[0, 1]

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Churn probability", f"{prob:.0%}")
    st.progress(float(prob))

with col2:
    if prob >= 0.7:
        st.error("**High risk** – this customer is likely to leave.")
        st.write("Suggested action: call the customer, offer a discount or a 1-year contract upgrade.")
    elif prob >= 0.4:
        st.warning("**Medium risk** – worth keeping an eye on.")
        st.write("Suggested action: send a loyalty offer or free add-on (e.g. tech support).")
    else:
        st.success("**Low risk** – this customer is likely to stay.")
        st.write("Suggested action: no special action needed.")

# Plain-language reasons based on patterns found in the data analysis
reasons = []
if contract == "Month-to-month":
    reasons.append("Month-to-month contract (easiest to cancel)")
if tenure < 12:
    reasons.append("New customer (less than a year)")
if internet == "Fiber optic":
    reasons.append("Fiber optic plan (higher price, higher churn in the data)")
if payment == "Electronic check":
    reasons.append("Pays by electronic check")
if support == "No":
    reasons.append("No tech support")
if security == "No":
    reasons.append("No online security")
if reasons:
    st.subheader("Risk factors for this customer")
    for r in reasons:
        st.write(f"- {r}")

with st.expander("See the data sent to the model"):
    st.dataframe(customer.T.rename(columns={0: "value"}).astype(str))

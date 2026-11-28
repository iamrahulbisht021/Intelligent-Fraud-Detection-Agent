import os

import pandas as pd
import streamlit as st

from fraud_agent import ACTIONS, FraudAgent

st.set_page_config(page_title="Fraud Detection Agent", layout="wide")


@st.cache_resource
def get_agent():
    return FraudAgent.load()


if not os.path.exists("agent_bundle.joblib"):
    st.error("agent_bundle.joblib not found. Run `python fraud_agent.py` first.")
    st.stop()

agent = get_agent()
FEATURES = agent.b["features"]

st.title("Cost-Sensitive Fraud Detection Agent")
st.caption("Rules + Bayesian reasoning + machine learning + anomaly detection, "
           "combined by Bayesian decision theory (minimum expected cost).")

with st.sidebar:
    st.header("Cost assumptions")
    c_fb = st.slider("Cost of blocking a genuine customer", 0, 1000, 50, 10)
    c_rev = st.slider("Cost of a manual review", 0, 200, 10, 5)
    st.markdown("Approving a fraud costs the **transaction amount**. "
                "Change the sliders and watch the decisions change.")


def show_result(res):
    """res = one row of the agent's output."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud probability", f"{res['fraud_prob']:.1%}")
    c2.metric("Amount", f"{res['amount']:.2f}")
    msg = f"Decision: {res['action']}"
    {"BLOCK": st.error, "REVIEW": st.warning, "APPROVE": st.success}[res["action"]](msg)
    risks = pd.DataFrame({"Expected cost": [res["risk_approve"], res["risk_review"],
                                            res["risk_block"]]}, index=ACTIONS)
    left, right = st.columns([1, 2])
    left.bar_chart(risks)
    right.markdown("**Why?**")
    for line in res["explanation"]:
        right.markdown(f"- {line}")


tab1, tab2, tab3 = st.tabs(["Try a sample", "Upload a CSV", "Manual entry"])

# ---- Tab 1: sample transactions -------------------------------------------
with tab1:
    if not os.path.exists("sample_transactions.csv"):
        st.warning("sample_transactions.csv not found. Run `python fraud_agent.py`.")
    else:
        sample = pd.read_csv("sample_transactions.csv")
        i = st.selectbox("Choose a transaction", range(len(sample)),
                         format_func=lambda k: f"Transaction #{k + 1}")
        row = sample.iloc[[i]]
        res = agent.decide(row[FEATURES], c_fb, c_rev).iloc[0]
        show_result(res)
        with st.expander("Reveal the true label (for the demo)"):
            st.write("FRAUD" if row["ActualLabel"].iloc[0] == 1 else "GENUINE")

# ---- Tab 2: upload ---------------------------------------------------------
with tab2:
    st.write("Upload a CSV with columns: " + ", ".join(FEATURES[:3]) + ", ... , Amount "
             "(same format as creditcard.csv; a Class column is ignored).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing[:5]} ...")
        else:
            df = df.head(2000)   # keep the demo fast
            out = agent.decide(df[FEATURES], c_fb, c_rev)
            st.write(out["action"].value_counts().rename("Transactions").to_frame().T)
            show = out.drop(columns=["explanation"]).round(4)
            st.dataframe(show.sort_values("fraud_prob", ascending=False),
                         use_container_width=True)
            st.download_button("Download decisions", show.to_csv(index=False),
                               "decisions.csv", "text/csv")
            k = st.number_input("Explain row number", 1, len(out), 1)
            show_result(out.iloc[int(k) - 1])

# ---- Tab 3: manual ----------------------------------------------------------
with tab3:
    st.write("Enter a transaction. Features not shown are set to 0 (average). "
             "Try V14 = -8, V12 = -8, V17 = -8, V10 = -6 for a suspicious one.")
    a, b = st.columns(2)
    amount = a.number_input("Amount", 0.0, 100000.0, 50.0)
    time_s = b.number_input("Time (seconds since first transaction)", 0.0, 200000.0, 40000.0)
    cols = st.columns(6)
    vals = {f: c.number_input(f, -30.0, 30.0, 0.0, 0.5)
            for f, c in zip(["V14", "V12", "V17", "V10", "V4", "V11"], cols)}
    if st.button("Analyse transaction"):
        row = {f: 0.0 for f in FEATURES}
        row.update(vals)
        row["Amount"], row["Time"] = amount, time_s
        show_result(agent.decide(pd.DataFrame([row]), c_fb, c_rev).iloc[0])

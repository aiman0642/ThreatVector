import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import analysis

st.set_page_config(page_title="ThreatVector", layout="wide")
st.title("ThreatVector: network attack detection")

@st.cache_resource(show_spinner="Analysing traffic, please wait...")
def get_result():
    with open("results.pkl", "rb") as f:
        return pickle.load(f)

result = get_result()
percentile = st.sidebar.slider("Alert threshold", 80, 99, 95)
pred, m = analysis.evaluate(result, percentile)

cols = st.columns(4)
cols[0].metric("Alerts", f"{pred.sum():,}")
cols[1].metric("Recall", f"{m['Recall']:.1%}")
cols[2].metric("Precision", f"{m['Precision']:.1%}")
cols[3].metric("False alarm rate", f"{m['False alarm rate']:.1%}")

table = pd.DataFrame({
    "PC1": result["points"][:, 0], "PC2": result["points"][:, 1],
    "Distance": result["scores"], "Category": result["category"],
    "Status": np.where(pred == 1, "Alert", "Normal"),
})

st.plotly_chart(px.scatter(table.sample(5000, random_state=42), x="PC1", y="PC2",
                           color="Status", hover_data=["Category"], title="PCA view"))
st.plotly_chart(px.line(y=result["cumulative"], title="Explained variance",
                        labels={"index": "Component number minus 1", "y": "Variance kept"}))
st.subheader("Most suspicious connections")
st.dataframe(table[pred == 1].sort_values("Distance", ascending=False).head(100))

"""Qatar Road Accident Injury Risk.  Run:  streamlit run app.py
Needs accident_model.pkl (created by the notebook) in the same folder."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def load():
    return joblib.load("accident_model.pkl")


art = load()
cats = art["categories"]

st.title("Qatar Road Accident Injury Risk")
st.caption("Estimates how likely a reported accident is to involve an injury "
           "(Qatar Ministry of Interior open data, 2020-2025).")

left, right = st.columns(2)
hours = [f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}" for h in range(24)]
hour = hours.index(left.select_slider("Hour of day", options=hours, value="9 AM"))   # back to 0-23 for the model
age = left.number_input("Driver age", 16, 90, 35)
classification = left.selectbox("Accident classification", cats["ACCIDENT_CLASSIFICATION"], format_func=str.title)
nature = left.selectbox("Accident nature", cats["ACCIDENT_NATURE"], format_func=str.title)
road_type = right.selectbox("Road type", cats["ROAD_TYPE"], format_func=str.title)
city = right.selectbox("City code", cats["CITY"])
zone = right.selectbox("Zone code", cats["ZONE"])

if st.button("Estimate risk", type="primary"):
    row = {"ROAD_TYPE": road_type, "ACCIDENT_CLASSIFICATION": classification,
           "ACCIDENT_NATURE": nature, "CITY": city, "ZONE": zone,
           "hour": hour, "driver_age": age}

    cat = art["encoder"].transform(pd.DataFrame([row])[art["CAT"]])
    num = pd.DataFrame([row])[art["NUM"]].to_numpy(dtype=float)
    score = float(art["model"].predict_proba(np.hstack([cat, num]))[0, 1])

    st.metric("Risk score", f"{score:.0%}")
    if score >= art["threshold"]:
        st.error(f"High risk (above the {art['threshold']:.0%} alert threshold): likely an injury accident.")
    else:
        st.success(f"Below the {art['threshold']:.0%} alert threshold: more likely property damage only.")
    st.caption("Relative risk score from a class-weighted model, not an exact probability. "
               "For analysis, not for decisions about individuals.")

from __future__ import annotations

import datetime as dt
from pathlib import Path

import streamlit as st

from predict import load_model, log_prediction, predict_event  # noqa: E402


st.set_page_config(page_title="Disaster Impact Classifier", page_icon="🌍", layout="centered")
st.title("Disaster Impact Classifier")
st.write("Estimate whether a disaster event is classified as a major disaster by the trained model.")
st.caption("This model is trained on synthetic event data. Treat predictions as an educational demonstration.")

@st.cache_resource
def get_model():
    return load_model()


with st.form("event_inputs"):
    left, right = st.columns(2)
    with left:
        disaster_type = st.selectbox(
            "Disaster type",
            ["Earthquake", "Landslide", "Wildfire", "Hurricane", "Drought", "Volcanic Eruption", "Flood"],
        )
        location = st.selectbox(
            "Country",
            ["India", "Indonesia", "Chile", "Turkey", "Italy", "Japan", "Philippines", "USA"],
        )
        event_date = st.date_input("Event date", value=dt.date(2025, 1, 1))
        severity = st.slider("Severity level", min_value=1, max_value=10, value=5)
        affected_population = st.number_input("Affected population", min_value=0, max_value=1000000, value=25000, step=500)
        aid_provided = st.selectbox("Aid provided", ["Yes", "No"])
    with right:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=22.0, step=0.1)
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=78.0, step=0.1)
        economic_loss = st.number_input("Estimated economic loss (USD)", min_value=0.0, max_value=1000000000.0, value=4000000.0, step=100000.0)
        response_time = st.number_input("Response time (hours)", min_value=0.0, max_value=500.0, value=36.0, step=1.0)
        damage_index = st.slider("Infrastructure damage index", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    submitted = st.form_submit_button("Estimate impact", type="primary", use_container_width=True)

if submitted:
    event = {
        "disaster_type": disaster_type,
        "location": location,
        "latitude": latitude,
        "longitude": longitude,
        "date": event_date.isoformat(),
        "severity_level": severity,
        "affected_population": affected_population,
        "estimated_economic_loss_usd": economic_loss,
        "response_time_hours": response_time,
        "aid_provided": aid_provided,
        "infrastructure_damage_index": damage_index,
    }
    output = predict_event(event, get_model())
    log_prediction(output)
    if output["is_major_disaster"] == 1:
        st.error("Model result: Major disaster")
    else:
        st.success("Model result: Not classified as a major disaster")
    if "probability_major" in output:
        st.metric("Estimated probability of major classification", f"{output['probability_major']:.1%}")
    else:
        st.caption("The selected model does not provide calibrated class probabilities.")


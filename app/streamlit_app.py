"""AeroGuard dashboard. Run: streamlit run app/streamlit_app.py"""

import os

import altair as alt
import pandas as pd
import streamlit as st

from aeroguard.config import DEPLOYED_MODELS_DIR, SAMPLES_DIR
from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.inference import DISCLAIMER, AeroGuardService, InvalidInputError, read_observations

SAMPLES = SAMPLES_DIR
REGIME_LABELS = {
    "auto": "Automatic (per engine)",
    "single_condition": "Single condition (sea level)",
    "multi_condition": "Six operating conditions",
}

st.set_page_config(page_title="AeroGuard", layout="wide")


@st.cache_resource
def get_service() -> AeroGuardService:
    return AeroGuardService.from_directory(
        os.environ.get("AEROGUARD_MODELS_DIR", DEPLOYED_MODELS_DIR)
    )


@st.cache_data
def parse(content: bytes, name: str) -> pd.DataFrame:
    return read_observations(content, name)


st.title("AeroGuard")
st.caption("Remaining Useful Life prediction for turbofan engines, with prediction intervals")
st.warning(DISCLAIMER)

try:
    service = get_service()
except FileNotFoundError as error:
    st.error(f"No trained model found. Build the bundles first ({error}).")
    st.stop()

with st.sidebar:
    st.header("Input")
    source = st.radio("Data source", ["Sample data", "Upload a file"])
    if source == "Sample data":
        names = sorted(p.name for p in SAMPLES.glob("*.csv"))
        default = names.index("sample_mixed.csv") if "sample_mixed.csv" in names else 0
        sample = st.selectbox("Sample", names, index=default)
        content, name = (SAMPLES / sample).read_bytes(), sample
    else:
        upload = st.file_uploader(
            "C-MAPSS text file (26 columns) or CSV with named columns", type=["txt", "csv"]
        )
        if upload is None:
            st.info("Upload a file to start, or choose sample data.")
            st.stop()
        content, name = upload.getvalue(), upload.name
    regime = st.selectbox(
        "Model",
        list(REGIME_LABELS),
        format_func=REGIME_LABELS.get,
        help="Automatic routing checks whether each engine ever leaves the sea-level condition.",
    )
    threshold = st.slider(
        "Flag engines whose interval lower bound is at or below (cycles)",
        0,
        100,
        30,
        help="A display setting chosen by you, not a validated maintenance rule.",
    )

try:
    frame = parse(content, name)
    predictions = service.predict(frame, regime)
except (InvalidInputError, UnicodeDecodeError, KeyError) as error:
    st.error(f"Cannot use this input: {error}")
    st.stop()

predictions["flagged"] = predictions["lower"] <= threshold
left, middle, right = st.columns(3)
left.metric("Engines", len(predictions))
middle.metric("Flagged", int(predictions["flagged"].sum()))
right.metric("Lowest predicted RUL", f"{predictions['predicted_rul'].min():.0f} cycles")

st.subheader("Fleet overview")
st.dataframe(
    predictions.round(1),
    hide_index=True,
    column_config={
        "unit_id": "Engine",
        "predicted_rul": "Predicted RUL",
        "lower": "Lower bound (90%)",
        "upper": "Upper bound (90%)",
        "cycle": "Last cycle",
        "early_life": "Early life",
        "warning": "Warning",
        "regime": "Model",
        "flagged": "Flagged",
    },
)
if predictions["early_life"].any():
    st.info(
        "Engines marked 'Early life' show little degradation yet. The model was trained on "
        "clipped targets, so their true remaining life can be much longer than predicted; "
        "the upper bound reflects this."
    )
st.download_button(
    "Download predictions (CSV)", predictions.to_csv(index=False), "aeroguard_predictions.csv"
)

st.subheader("Engine detail")
# Open on the most urgent engine: the one with the lowest predicted RUL.
most_urgent = int(predictions["predicted_rul"].to_numpy().argmin())
unit = st.selectbox("Engine", predictions["unit_id"], index=most_urgent)
engine_regime = predictions.set_index("unit_id").loc[unit, "regime"]
trajectory = service.trajectory(frame, unit, engine_regime)
band = (
    alt.Chart(trajectory)
    .mark_area(opacity=0.25)
    .encode(x=alt.X("cycle", title="Cycle"), y=alt.Y("lower", title="RUL (cycles)"), y2="upper")
)
line = alt.Chart(trajectory).mark_line().encode(x="cycle", y="predicted_rul")
st.altair_chart(band + line, width="stretch")
st.caption(
    "Predicted RUL at every cycle using only the data up to that cycle; shaded: 90% interval."
)

sensors = st.multiselect(
    "Sensors", list(SENSOR_COLUMNS), default=["sensor_4", "sensor_11", "sensor_12"]
)
if sensors:
    engine = frame[frame["unit_id"] == unit].melt("cycle", sensors, "sensor", "value")
    chart = (
        alt.Chart(engine)
        .mark_line()
        .encode(x="cycle", y=alt.Y("value", scale=alt.Scale(zero=False)), color="sensor")
        .facet(row="sensor")
        .resolve_scale(y="independent")
    )
    st.altair_chart(chart)

with st.expander("Model information"):
    st.json(service.metadata())

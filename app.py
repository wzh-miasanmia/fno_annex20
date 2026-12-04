from base64 import b64encode

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inference import ROOT, ROOM, SOURCE_BOUNDS, axes, load_predictor
from inverse import SourceLocator, sample_measurements


INK = "#263735"
TEAL = "#176259"
AMBER = "#bc5728"
PAPER = "https://doi.org/10.1016/j.buildenv.2026.115451"
CONCENTRATION = ["#f6faf8", "#cedee0", "#83b4bf", "#46859a", "#265674", "#1a3654"]
STRENGTH_RANGE = (0.5, 2.0)
DEFAULT_SOURCE = (6.6875, 1.6875, 1.0)


@st.cache_resource
def predictor():
    return load_predictor(st.secrets["ANNEX20_MODEL_KEY"])


@st.cache_resource
def locator():
    return SourceLocator(predictor())


def room_chart(fig, title, inverse=False):
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=420, margin=dict(l=54, r=32, b=100 if inverse else 55, t=55),
        plot_bgcolor="#f5f8f6", paper_bgcolor="#ffffff", font=dict(color=INK),
        xaxis=dict(title="x (m)", range=[0, 9], constrain="domain",
                   gridcolor="#e2e8e5", dtick=1),
        yaxis=dict(title="y (m)", range=[0, 3], scaleanchor="x",
                   constrain="domain", gridcolor="#e2e8e5", dtick=0.5),
        legend=dict(orientation="h", x=0.0, y=-0.26, yanchor="top"),
        showlegend=inverse, dragmode="pan",
    )
    return fig


def forward_chart(concentration, color_max):
    x, y = axes()
    fig = go.Figure(go.Heatmap(
        x=x, y=y, z=concentration, zmin=0, zmax=color_max, colorscale=CONCENTRATION,
        colorbar=dict(title=dict(text="C", side="top"), thickness=14, outlinewidth=0),
        hovertemplate="x %{x:.2f} m · y %{y:.2f} m<br>C %{z:.3g}<extra></extra>",
    ))
    return room_chart(fig, "Predicted concentration")


def inverse_chart(sensors, estimate):
    sx, sy = np.meshgrid(np.arange(.125, ROOM[0], .25), np.arange(.125, ROOM[1], .25))
    fig = go.Figure(go.Scattergl(
        x=sx.ravel(), y=sy.ravel(), mode="markers", name="Placement point",
        marker=dict(color="#90a5a2", opacity=.46, size=8),
        hovertemplate="Add sensor at (%{x:.3f}, %{y:.3f}) m<extra></extra>",
        showlegend=False,
    ))
    fig.add_scatter(
        x=sensors[:, 0], y=sensors[:, 1], text=list(range(1, len(sensors) + 1)),
        mode="markers", name="Sensor", marker=dict(color=TEAL, size=10),
        hovertemplate="Sensor %{text} · (%{x:.3f}, %{y:.3f}) m<extra></extra>",
    )
    if estimate is not None:
        fig.add_scatter(
            x=[estimate.x], y=[estimate.y], mode="markers", name="Recovered source",
            marker=dict(color=AMBER, size=13, symbol="diamond"),
            hovertemplate="Recovered source (%{x:.3f}, %{y:.3f}) m<extra></extra>",
        )
    room_chart(fig, "Place sensors by clicking the dots", inverse=True)
    fig.update_layout(clickmode="event+select", uirevision="sensor-map")
    return fig


def figure(chart, key):
    st.plotly_chart(chart, key=key, width="stretch", config={"displaylogo": False})


def show_forward():
    # Streamlit discards widgets that are not rendered on the localization page.
    # Restore them from the last applied scenario when returning to this view.
    saved_x, saved_y, saved_q = st.session_state.get("demo_source", DEFAULT_SOURCE)
    st.session_state.setdefault("forward_x", saved_x)
    st.session_state.setdefault("forward_y", saved_y)
    st.session_state.setdefault("forward_q", saved_q)
    with st.sidebar:
        with st.form("source"):
            st.subheader("Source")
            sx = st.slider("x position (m)", *SOURCE_BOUNDS[0], step=.0125, format="%.4f", key="forward_x")
            sy = st.slider("y position (m)", *SOURCE_BOUNDS[1], step=.0125, format="%.4f", key="forward_y")
            run = st.form_submit_button("Predict concentration", type="primary", width="stretch")
        q = st.slider("Normalized release strength q", *STRENGTH_RANGE, step=.05, format="%.2f", key="forward_q")
    if run or "forward_result" not in st.session_state:
        with st.spinner("Predicting concentration…"):
            st.session_state.forward_result = (sx, sy, predictor().concentration(sx, sy, 1.0))
    sx, sy, values = st.session_state.forward_result
    st.session_state.demo_source = (sx, sy, q)
    figure(forward_chart(q * values, STRENGTH_RANGE[1] * float(np.max(values))), "forward")


def default_sensors():
    return [{"x": round(x, 3), "y": 1.49, "c": np.nan} for x in np.linspace(.2, 8.8, 8)]


def set_sensors(rows):
    st.session_state.sensors = rows
    st.session_state.sensor_revision += 1
    st.rerun()


def save_sensor_edits(widget):
    edits = st.session_state[widget]
    removed = set(edits["deleted_rows"])
    st.session_state.sensors = [
        {**row, **edits["edited_rows"].get(i, {})}
        for i, row in enumerate(st.session_state.sensors) if i not in removed
    ] + edits["added_rows"]
    st.session_state.sensor_revision += 1


def sensor_editor(manual):
    data = pd.DataFrame(st.session_state.sensors, columns=["x", "y", "c"], dtype=float)
    widget = f"sensor_table_{st.session_state.sensor_revision}"
    return st.data_editor(
        data, key=widget, on_change=save_sensor_edits, args=(widget,), hide_index=True,
        width="stretch", num_rows="dynamic", column_order=["x", "y", "c"] if manual else ["x", "y"],
        column_config={
            "x": st.column_config.NumberColumn("x (m)", min_value=0., max_value=ROOM[0], format="%.3f"),
            "y": st.column_config.NumberColumn("y (m)", min_value=0., max_value=ROOM[1], format="%.3f"),
            "c": st.column_config.NumberColumn("C (dimensionless)", min_value=0., format="%.6f"),
        },
    )


def show_inverse():
    st.session_state.setdefault("sensors", default_sensors())
    st.session_state.setdefault("sensor_revision", 0)
    with st.sidebar:
        mode = st.radio("Sensor readings", ["Simulated from forward source", "Enter concentrations"])
        manual = mode == "Enter concentrations"
        run = st.button("Estimate source", type="primary", width="stretch")
        first, second = st.columns(2)
        if first.button("Clear sensors"):
            set_sensors([])
        if second.button("Reset layout"):
            set_sensors(default_sensors())

    chart = st.container()
    with st.expander("Sensor coordinates and readings", expanded=manual):
        edited = sensor_editor(manual)
    readings = edited["c"].to_numpy()
    coords = edited[["x", "y"]].to_numpy()
    valid = np.isfinite(coords).all(axis=1) & (coords >= 0).all(axis=1) & (coords <= ROOM).all(axis=1)
    points = coords[valid]
    demo = st.session_state.get("demo_source", DEFAULT_SOURCE)
    key = (coords.tobytes(), readings.tobytes() if manual else demo, manual)

    if run:
        if not valid.all() or len(np.unique(points, axis=0)) < 3 or len(np.unique(points, axis=0)) != len(points):
            st.warning("Place at least three sensors at distinct positions inside the room.")
        elif manual and (not np.isfinite(readings).all() or (readings < 0).any() or readings.max() <= 0):
            st.warning("Enter a nonnegative concentration for each sensor, including at least one positive reading.")
        else:
            with st.spinner("Screening source positions and refining the estimate…"):
                observations = readings if manual else sample_measurements(predictor().concentration(*demo), points)
                st.session_state.inverse_result = (key, locator().locate(points, observations))

    saved = st.session_state.get("inverse_result")
    estimate = saved[1] if saved is not None and saved[0] == key else None
    with chart:
        event = st.plotly_chart(
            inverse_chart(points, estimate), key=f"sensor_map_{st.session_state.sensor_revision}", width="stretch",
            config={"displaylogo": False}, on_select="rerun", selection_mode="points",
        )
    for selected in event.selection.points:
        if selected.get("curve_number", selected.get("curveNumber")) == 0:
            xy = np.array([selected["x"], selected["y"]])
            if not np.isclose(coords, xy).all(axis=1).any():
                set_sensors([*edited.to_dict("records"), {"x": xy[0], "y": xy[1], "c": np.nan}])
    if estimate is not None:
        x, y, z = st.columns(3)
        x.metric("Recovered source (x, y)", f"({estimate.x:.3f}, {estimate.y:.3f}) m")
        y.metric("Recovered strength q", f"{estimate.strength:.3f}")
        z.metric("Sensor RMSE", f"{estimate.rmse:.3g}")


def main():
    st.set_page_config(page_title="Annex 20 · Fixed-flow FNO", layout="wide")
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] { max-width: 1080px; padding-top: 2.5rem; }
        </style>
    """)
    title, brand = st.columns([4, 1], vertical_alignment="center")
    title.title("Annex 20")
    logo = b64encode((ROOT / "assets/hri-logo.jpg").read_bytes()).decode("ascii")
    brand.html(
        '<div style="text-align:right">'
        f'<img src="data:image/jpeg;base64,{logo}" alt="Hermann-Rietschel-Institut, TU Berlin" '
        'style="display:inline-block;width:min(100%,150px);height:auto">'
        '</div>'
    )
    st.write("Explore the paper’s concentration predictions and source recovery at a fixed inlet speed of **0.2 m/s**.")
    st.markdown(f"[Read the paper · Building and Environment]({PAPER})")
    view = st.segmented_control("View", ["Forward prediction", "Source localization"], default="Forward prediction")
    if view == "Source localization":
        show_inverse()
    else:
        show_forward()


if __name__ == "__main__":
    main()

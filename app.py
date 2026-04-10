from __future__ import annotations

import io
from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import analyze_observed, interpolate_rbf, interpolate_kriging, prepare_dataset, RESPONSES


@st.cache_data(show_spinner=False)
def read_excel(uploaded_bytes: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(uploaded_bytes))


WEIGHT_PRESETS: Dict[str, Dict[str, int]] = {
    "Balanced": {"I_Cd": 2, "I_Hg": 2, "E_Cd": 1, "E_Hg": 1},
    "Intensity-priority": {"I_Cd": 4, "I_Hg": 4, "E_Cd": 1, "E_Hg": 1},
    "Low-potential-priority": {"I_Cd": 1, "I_Hg": 1, "E_Cd": 4, "E_Hg": 4},
    "Cd-priority": {"I_Cd": 4, "I_Hg": 1, "E_Cd": 3, "E_Hg": 1},
    "Hg-priority": {"I_Cd": 1, "I_Hg": 4, "E_Cd": 1, "E_Hg": 3},
}

DISPLAY_COLS = ["Modulation_Amplitude(V)", "Frequency", "I_Cd", "I_Hg", "E_Cd", "E_Hg", "delta_E", "desirability"]
DISPLAY_NAMES = {
    "Modulation_Amplitude(V)": "Amplitude (V)",
    "Frequency": "Frequency",
    "I_Cd": "I_Cd",
    "I_Hg": "I_Hg",
    "E_Cd": "E_Cd (V)",
    "E_Hg": "E_Hg (V)",
    "delta_E": "|ΔE| (V)",
    "desirability": "Scor",
}


def build_pareto_plot(data: pd.DataFrame, best: pd.Series, title: str = "Spațiul parametrilor") -> go.Figure:
    fig = go.Figure()

    infeasible = data[~data["is_feasible"]]
    feasible = data[data["is_feasible"] & ~data["is_pareto"]]
    pareto = data[data["is_pareto"]]

    if not infeasible.empty:
        fig.add_trace(go.Scatter(
            x=infeasible["Modulation_Amplitude(V)"], y=infeasible["Frequency"],
            mode="markers", name="Ne-fezabil",
            marker=dict(size=4, opacity=0.15, color="gray"),
        ))
    if not feasible.empty:
        fig.add_trace(go.Scatter(
            x=feasible["Modulation_Amplitude(V)"], y=feasible["Frequency"],
            mode="markers", name="Fezabil",
            marker=dict(size=5, opacity=0.30, color="steelblue"),
        ))
    if not pareto.empty:
        fig.add_trace(go.Scatter(
            x=pareto["Modulation_Amplitude(V)"], y=pareto["Frequency"],
            mode="markers", name="Pareto",
            marker=dict(size=10, symbol="diamond", color="orange"),
        ))
    fig.add_trace(go.Scatter(
        x=[best["Modulation_Amplitude(V)"]], y=[best["Frequency"]],
        mode="markers", name="Cel mai bun punct",
        marker=dict(size=14, symbol="star", color="gold", line=dict(width=1, color="black")),
    ))

    fig.update_layout(title=title, xaxis_title="Modulation Amplitude (V)", yaxis_title="Frequency")
    return fig


def render_analysis(data: pd.DataFrame, label: str, duplicates: pd.DataFrame | None = None):
    """Render Pareto results for a given dataset (observed or interpolated)."""
    feasible = data[data["is_feasible"]]
    pareto = data[data["is_pareto"]].sort_values("desirability", ascending=False)
    valid = data.dropna(subset=["desirability"])

    if valid.empty:
        st.error("Nu există soluții fezabile cu pragul ΔE curent. Încearcă o valoare mai mică.")
        return

    best = valid.sort_values("desirability", ascending=False).iloc[0]

    # ── Cel mai bun punct ──
    st.header(f"Cel mai bun punct — {label}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Amplitudine (V)", f"{best['Modulation_Amplitude(V)']:.4f}")
    c2.metric("Frecvență", f"{best['Frequency']:.4f}")
    c3.metric("|ΔE| (V)", f"{best['delta_E']:.4f}")
    c4.metric("Scor desirability", f"{best['desirability']:.4f}")

    # Verifică dacă avem intervale de încredere (Kriging)
    has_std = all(f"{r}_std" in best.index for r in RESPONSES)

    if has_std:
        st.markdown(
            f"**I_Cd** = {best['I_Cd']:.6f} ± {best['I_Cd_std']:.6f} &nbsp;&nbsp; "
            f"**I_Hg** = {best['I_Hg']:.6f} ± {best['I_Hg_std']:.6f} &nbsp;&nbsp; "
            f"**E_Cd** = {best['E_Cd']:.6f} ± {best['E_Cd_std']:.6f} V &nbsp;&nbsp; "
            f"**E_Hg** = {best['E_Hg']:.6f} ± {best['E_Hg_std']:.6f} V"
        )
    else:
        st.markdown(
            f"**I_Cd** = {best['I_Cd']:.6f} &nbsp;&nbsp; "
            f"**I_Hg** = {best['I_Hg']:.6f} &nbsp;&nbsp; "
            f"**E_Cd** = {best['E_Cd']:.6f} V &nbsp;&nbsp; "
            f"**E_Hg** = {best['E_Hg']:.6f} V"
        )

    # ── Front Pareto ──
    st.markdown("---")
    st.subheader("Front Pareto")
    st.caption(
        "Punctele Pareto sunt cele pentru care nu există alt punct mai bun simultan pe toate obiectivele "
        "(maximizare I_Cd, I_Hg și minimizare E_Cd, E_Hg). "
        "Orice îmbunătățire a unui obiectiv implică degradarea altuia."
    )

    if pareto.empty:
        st.warning("Nu există soluții Pareto cu setările curente.")
    else:
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Soluții Pareto", len(pareto))
        mc2.metric("Soluții fezabile", f"{len(feasible)} / {len(data)}")
        mc3.metric("Total puncte analizate", len(data))

        # Adaugă coloanele de incertitudine dacă există (Kriging)
        has_std_cols = all(f"{r}_std" in pareto.columns for r in RESPONSES)
        if has_std_cols:
            std_cols = [f"{r}_std" for r in RESPONSES]
            std_names = {f"{r}_std": f"±{r}" for r in RESPONSES}
            pareto_display = pareto[DISPLAY_COLS + std_cols].rename(columns={**DISPLAY_NAMES, **std_names})
        else:
            pareto_display = pareto[DISPLAY_COLS].rename(columns=DISPLAY_NAMES)
        st.dataframe(pareto_display.head(30), use_container_width=True, hide_index=True)
        if len(pareto_display) > 30:
            st.caption(f"Primele 30 din {len(pareto_display)} soluții Pareto.")

    # ── Grafic ──
    st.markdown("---")
    st.plotly_chart(build_pareto_plot(data, best, title=f"Spațiul parametrilor — {label}"), use_container_width=True)

    # ── Date ──
    with st.expander("Toate punctele"):
        if duplicates is not None and not duplicates.empty:
            st.warning(f"{len(duplicates)} combinații duplicate detectate (s-a folosit media).")
        all_display = data[DISPLAY_COLS + ["is_feasible", "is_pareto"]].rename(columns=DISPLAY_NAMES)
        st.dataframe(all_display, use_container_width=True, hide_index=True)

    # ── Export ──
    st.markdown("---")
    safe_label = label.lower().replace(" ", "_")
    col1, col2 = st.columns(2)
    with col1:
        pareto_csv = pareto[DISPLAY_COLS].to_csv(index=False).encode("utf-8")
        st.download_button(f"Descarcă Pareto ({label}) .csv", pareto_csv, f"swasv_pareto_{safe_label}.csv", "text/csv")
    with col2:
        all_csv = data.to_csv(index=False).encode("utf-8")
        st.download_button(f"Descarcă toate punctele ({label}) .csv", all_csv, f"swasv_all_{safe_label}.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="SWASV Optimizer", layout="wide")
    st.title("SWASV Optimizer")

    # ── Sidebar ──
    with st.sidebar:
        st.header("Fișier")
        uploaded = st.file_uploader("Încarcă fișierul Excel", type=["xlsx", "xls"])
        st.markdown("**Coloane necesare:** `Metal`, `I(A)`, `E(V)`, `Modulation_Amplitude(V)`, `Frequency`")

        st.header("Constrângeri")
        delta_min = st.number_input("Prag minim |E_Cd - E_Hg|", min_value=0.0, value=0.20, step=0.01, format="%.3f")

        st.header("Ponderi desirability")
        preset = st.selectbox("Preset", ["Custom"] + list(WEIGHT_PRESETS.keys()), index=1)
        if preset == "Custom":
            weights = {
                "I_Cd": st.slider("I_Cd (maximizare intensitate)", 1, 5, 2),
                "I_Hg": st.slider("I_Hg (maximizare intensitate)", 1, 5, 2),
                "E_Cd": st.slider("E_Cd (minimizare potențial)", 1, 5, 1),
                "E_Hg": st.slider("E_Hg (minimizare potențial)", 1, 5, 1),
            }
        else:
            weights = WEIGHT_PRESETS[preset]
            st.write(weights)

        st.header("Interpolare")
        use_interpolation = st.checkbox("Interpolează pe tot intervalul", value=False)
        interp_method = "RBF"
        grid_resolution = 70
        rbf_smoothing = 0.0
        if use_interpolation:
            interp_method = st.radio(
                "Metodă de interpolare",
                ["RBF", "Kriging (GPR)"],
                index=0,
                help="RBF = interpolare rapidă. Kriging = mai lent dar oferă interval de încredere (±).",
            )
            grid_resolution = st.slider("Rezoluția gridului", 30, 120, 70, 5)
            if interp_method == "RBF":
                rbf_smoothing = st.number_input("Smoothing RBF", min_value=0.0, value=0.0, step=0.0005, format="%.4f",
                                                help="0 = interpolare exactă prin puncte. Valori mai mari netezesc suprafața.")

    if uploaded is None:
        st.info("Încarcă fișierul Excel din bara laterală pentru a începe analiza.")
        st.stop()

    # ── Citire și validare ──
    try:
        df_long = read_excel(uploaded.getvalue())
        df_long, df_wide, duplicates = prepare_dataset(df_long)
    except Exception as exc:
        st.error(f"Fișier invalid: {exc}")
        st.stop()

    # ── Analiză pe date observate ──
    observed = analyze_observed(df_wide, delta_min=delta_min, weights=weights)

    if use_interpolation:
        method_label = interp_method
        with st.spinner(f"Interpolez cu {method_label}..."):
            if interp_method == "RBF":
                interpolated = interpolate_rbf(
                    df_wide,
                    resolution=grid_resolution,
                    smoothing=rbf_smoothing,
                    delta_min=delta_min,
                    weights=weights,
                )
            else:
                interpolated = interpolate_kriging(
                    df_wide,
                    resolution=grid_resolution,
                    delta_min=delta_min,
                    weights=weights,
                )

        tab_obs, tab_interp = st.tabs(["Puncte experimentale", f"Interpolare {method_label}"])

        with tab_obs:
            render_analysis(observed, label="date experimentale", duplicates=duplicates)

        with tab_interp:
            render_analysis(interpolated, label=f"interpolare {method_label}")
            if interp_method == "Kriging (GPR)":
                st.info(
                    "Kriging oferă interval de încredere (±) pentru fiecare estimare. "
                    "Valori ± mari indică zone unde modelul e nesigur — noi experimente acolo ar fi cele mai informative."
                )
            st.caption("Valorile interpolate trebuie validate experimental.")
    else:
        render_analysis(observed, label="date experimentale", duplicates=duplicates)


if __name__ == "__main__":
    main()

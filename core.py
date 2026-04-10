from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


REQUIRED_COLUMNS = [
    "Metal",
    "I(A)",
    "E(V)",
    "Modulation_Amplitude(V)",
    "Frequency",
]
RESPONSES = ["I_Cd", "I_Hg", "E_Cd", "E_Hg"]
INPUTS = ["Modulation_Amplitude(V)", "Frequency"]


def prepare_dataset(df_long: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [c for c in REQUIRED_COLUMNS if c not in df_long.columns]
    if missing:
        raise ValueError(f"Lipsesc coloanele obligatorii: {missing}")

    df = df_long.copy()
    df["Metal"] = df["Metal"].astype(str).str.strip()

    for col in ["I(A)", "E(V)", "Modulation_Amplitude(V)", "Frequency"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["I(A)", "E(V)", "Modulation_Amplitude(V)", "Frequency"]].isna().any().any():
        raise ValueError("Există valori lipsă sau nenumerice în coloanele măsurate.")

    metals = set(df["Metal"].unique())
    needed = {"Cd", "Hg"}
    if not needed.issubset(metals):
        raise ValueError(f"Fișierul trebuie să conțină metalele {sorted(needed)}. Găsite: {sorted(metals)}")

    duplicate_check = (
        df.groupby(["Modulation_Amplitude(V)", "Frequency", "Metal"], dropna=False)
        .size()
        .reset_index(name="n_obs")
    )
    duplicates = duplicate_check[duplicate_check["n_obs"] > 1].copy()

    wide = df.pivot_table(
        index=["Modulation_Amplitude(V)", "Frequency"],
        columns="Metal",
        values=["I(A)", "E(V)"],
        aggfunc="mean",
    )
    wide.columns = [f"{measure.split('(')[0].strip()}_{metal}" for measure, metal in wide.columns]
    wide = wide.reset_index()

    expected = ["Modulation_Amplitude(V)", "Frequency", "I_Cd", "I_Hg", "E_Cd", "E_Hg"]
    missing_wide = [c for c in expected if c not in wide.columns]
    if missing_wide:
        raise ValueError(f"Nu am putut reconstrui setul wide. Lipsesc: {missing_wide}")

    wide = wide[expected].sort_values(INPUTS).reset_index(drop=True)
    return df, wide, duplicates


def filter_feasible(df: pd.DataFrame, delta_min: float) -> pd.DataFrame:
    out = df.copy()
    out["delta_E"] = (out["E_Cd"] - out["E_Hg"]).abs()
    out["delta_margin"] = out["delta_E"] - delta_min
    out["is_feasible"] = out["delta_E"] >= delta_min
    return out


def pareto_mask(objectives: np.ndarray, maximize: List[bool]) -> np.ndarray:
    vals = objectives.copy().astype(float)
    for j, is_max in enumerate(maximize):
        if is_max:
            vals[:, j] = -vals[:, j]
    n = vals.shape[0]
    efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not efficient[i]:
            continue
        dominators = np.all(vals <= vals[i], axis=1) & np.any(vals < vals[i], axis=1)
        dominators[i] = False
        if np.any(dominators):
            efficient[i] = False
    return efficient


def add_pareto_info(df_feasible: pd.DataFrame) -> pd.DataFrame:
    out = df_feasible.copy()
    out["is_pareto"] = False
    feasible_only = out[out["is_feasible"]].copy()
    if feasible_only.empty:
        return out
    obj = feasible_only[RESPONSES].to_numpy()
    mask = pareto_mask(obj, maximize=[True, True, False, False])
    out.loc[feasible_only.index, "is_pareto"] = mask
    return out


def _larger_better(x: np.ndarray) -> np.ndarray:
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    if np.isclose(xmax, xmin):
        return np.ones_like(x)
    return np.clip((x - xmin) / (xmax - xmin), 0, 1)


def _smaller_better(x: np.ndarray) -> np.ndarray:
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    if np.isclose(xmax, xmin):
        return np.ones_like(x)
    return np.clip((xmax - x) / (xmax - xmin), 0, 1)


def add_desirability(df: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    d_icd = _larger_better(out["I_Cd"].to_numpy())
    d_ihg = _larger_better(out["I_Hg"].to_numpy())
    d_ecd = _smaller_better(out["E_Cd"].to_numpy())
    d_ehg = _smaller_better(out["E_Hg"].to_numpy())
    out["d_I_Cd"] = d_icd
    out["d_I_Hg"] = d_ihg
    out["d_E_Cd"] = d_ecd
    out["d_E_Hg"] = d_ehg

    all_d = np.vstack([d_icd, d_ihg, d_ecd, d_ehg]).T
    w = np.array([weights["I_Cd"], weights["I_Hg"], weights["E_Cd"], weights["E_Hg"]], dtype=float)
    w = np.where(w <= 0, 1.0, w)
    weighted_geom = np.exp(np.sum(w * np.log(np.clip(all_d, 1e-12, 1.0)), axis=1) / np.sum(w))
    out["desirability"] = weighted_geom
    out.loc[~out["is_feasible"], "desirability"] = np.nan
    return out


def analyze_observed(
    wide: pd.DataFrame,
    delta_min: float,
    weights: Dict[str, float],
) -> pd.DataFrame:
    out = filter_feasible(wide, delta_min=delta_min)
    out = add_pareto_info(out)
    out = add_desirability(out, weights=weights)
    return out


def _make_grid_points(wide: pd.DataFrame, resolution: int) -> Tuple[pd.DataFrame, np.ndarray]:
    amps = np.linspace(wide["Modulation_Amplitude(V)"].min(), wide["Modulation_Amplitude(V)"].max(), resolution)
    freqs = np.linspace(wide["Frequency"].min(), wide["Frequency"].max(), resolution)
    A, F = np.meshgrid(amps, freqs)
    grid = pd.DataFrame({"Modulation_Amplitude(V)": A.ravel(), "Frequency": F.ravel()})
    return grid, grid[INPUTS].to_numpy()


def interpolate_rbf(
    wide: pd.DataFrame,
    resolution: int,
    smoothing: float,
    delta_min: float,
    weights: Dict[str, float],
) -> pd.DataFrame:
    X = wide[INPUTS].to_numpy()
    grid, Xg = _make_grid_points(wide, resolution)

    for response in RESPONSES:
        y = wide[response].to_numpy()
        rbf = RBFInterpolator(X, y.reshape(-1, 1), smoothing=smoothing, kernel="thin_plate_spline")
        grid[response] = rbf(Xg).reshape(-1)

    grid = filter_feasible(grid, delta_min=delta_min)
    grid = add_pareto_info(grid)
    grid = add_desirability(grid, weights=weights)
    return grid


def interpolate_kriging(
    wide: pd.DataFrame,
    resolution: int,
    delta_min: float,
    weights: Dict[str, float],
) -> pd.DataFrame:
    X_raw = wide[INPUTS].to_numpy()
    grid, _ = _make_grid_points(wide, resolution)

    # Scalare — GPR e sensibil la scara variabilelor
    scaler_X = StandardScaler().fit(X_raw)
    X_scaled = scaler_X.transform(X_raw)
    Xg_scaled = scaler_X.transform(grid[INPUTS].to_numpy())

    for response in RESPONSES:
        y = wide[response].to_numpy()
        scaler_y = StandardScaler().fit(y.reshape(-1, 1))
        y_scaled = scaler_y.transform(y.reshape(-1, 1)).ravel()

        kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
        gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, normalize_y=False)
        gpr.fit(X_scaled, y_scaled)

        pred_scaled, std_scaled = gpr.predict(Xg_scaled, return_std=True)

        # Inversare scalare
        pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        std = std_scaled * scaler_y.scale_[0]

        grid[response] = pred
        grid[f"{response}_std"] = std

    grid = filter_feasible(grid, delta_min=delta_min)
    grid = add_pareto_info(grid)
    grid = add_desirability(grid, weights=weights)
    return grid

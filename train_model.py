"""
Global Earthquake Risk Forecast (M5.5+) — ML Pipeline
Trains a temporal HistGradientBoostingClassifier on USGS 2°×2° grid history
and exports JSON assets for the interactive Globe.gl dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import BallTree

# Grid & model configuration
LAT_STEP = 2.0
LNG_STEP = 2.0
N_LAT = int(180.0 / LAT_STEP)  # 90 (-90 to 90)
N_LNG = int(360.0 / LNG_STEP)  # 180 (-180 to 180)
N_CELLS = N_LAT * N_LNG  # 16,200

START_YEAR = 1990
END_YEAR = 2026
TRAIN_YEARS = list(range(2000, 2015))  # 2000–2014 (inclusive)
TEST_YEARS = list(range(2018, 2026))   # 2018–2025 (exclude partial year 2026)
FORECAST_YEAR = 2026                   # Forecast using strictly < 2026 history

EARTH_RADIUS_KM = 6371.0
RADIUS_LOCAL_KM = 250.0
RADIUS_REGIONAL_KM = 700.0
TOP_FRACTION = 0.05

FEATURE_NAMES = [
    "self_avg",
    "self_last1",
    "self_last5",
    "nbr250_avg",
    "nbr250_last1",
    "nbr250_last5",
    "nbr700_avg",
    "nbr700_last1",
    "nbr700_last5",
]

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "public" / "data"


def locate_dataset() -> Path:
    """Look for query.csv in project root first, then data/query.csv."""
    candidates = [ROOT / "query.csv", ROOT / "data" / "query.csv"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find query.csv in project root or data/query.csv"
    )


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Load USGS CSV, keep only true earthquakes, parse UTC timestamps."""
    df = pd.read_csv(csv_path)
    raw_count = len(df)
    if "type" in df.columns:
        excluded = df[df["type"] != "earthquake"]["type"].value_counts().to_dict()
        df = df[df["type"] == "earthquake"].copy()
    else:
        excluded = {}

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time", "latitude", "longitude", "mag"]).copy()
    df["year"] = df["time"].dt.year.astype(int)
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").fillna(0.0)
    df["place"] = df["place"].fillna("Unknown region").astype(str)

    # Filter strictly to M5.5+ and configured year window
    df = df[(df["mag"] >= 5.5) & (df["year"] >= START_YEAR) & (df["year"] <= END_YEAR)].copy()
    df = df[["latitude", "longitude", "depth", "mag", "place", "year", "time"]]
    df = df.sort_values("time").reset_index(drop=True)

    print(f"Loaded {csv_path.relative_to(ROOT)}: {raw_count:,} raw rows -> {len(df):,} M5.5+ earthquakes")
    if excluded:
        print(f"  Excluded non-earthquake types: {excluded}")
    return df


def build_grid_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Return center (lat, lng) arrays for all 16,200 2°×2° cells."""
    lat_centers = -90.0 + (np.arange(N_LAT) + 0.5) * LAT_STEP
    lng_centers = -180.0 + (np.arange(N_LNG) + 0.5) * LNG_STEP
    grid_lat, grid_lng = np.meshgrid(lat_centers, lng_centers, indexing="ij")
    return grid_lat.ravel(), grid_lng.ravel()


def assign_cell_ids(lat: np.ndarray, lng: np.ndarray) -> np.ndarray:
    """Map (lat, lng) coordinates to flat 2°×2° cell IDs."""
    lat_idx = np.clip(np.floor((lat + 90.0) / LAT_STEP).astype(int), 0, N_LAT - 1)
    lng_idx = np.clip(np.floor((lng + 180.0) / LNG_STEP).astype(int), 0, N_LNG - 1)
    return lat_idx * N_LNG + lng_idx


def build_count_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Aggregate earthquake counts per (year, cell_id) for 1990–2026."""
    years = list(range(START_YEAR, END_YEAR + 1))
    counts = np.zeros((len(years), N_CELLS), dtype=np.float32)

    cell_ids = assign_cell_ids(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    year_idx = df["year"].to_numpy() - START_YEAR
    np.add.at(counts, (year_idx, cell_ids), 1.0)
    return counts, years


def build_sparse_kernel(
    lat_centers: np.ndarray,
    lng_centers: np.ndarray,
    radius_km: float,
    sigma_km: float,
) -> sparse.csr_matrix:
    """
    Build a row-normalized great-circle (Haversine) Gaussian smoothing kernel
    over all 16,200 grid cells using scikit-learn's BallTree.
    """
    coords_rad = np.column_stack([np.radians(lat_centers), np.radians(lng_centers)])
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = radius_km / EARTH_RADIUS_KM

    ind_list, dist_list = tree.query_radius(
        coords_rad, r=radius_rad, return_distance=True, sort_results=False
    )

    rows = np.repeat(np.arange(N_CELLS, dtype=np.int32), [len(a) for a in ind_list])
    cols = np.concatenate(ind_list).astype(np.int32)
    dists_km = np.concatenate(dist_list) * EARTH_RADIUS_KM
    weights = np.exp(-0.5 * (dists_km / sigma_km) ** 2).astype(np.float32)

    mat = sparse.csr_matrix((weights, (rows, cols)), shape=(N_CELLS, N_CELLS), dtype=np.float32)
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    inv_sums = np.where(row_sums > 0, 1.0 / row_sums, 0.0).astype(np.float32)
    return sparse.diags(inv_sums, dtype=np.float32) @ mat


def build_features_for_year(
    counts: np.ndarray,
    year: int,
    w_local: sparse.csr_matrix,
    w_regional: sparse.csr_matrix,
) -> np.ndarray:
    """Compute strictly backward-looking features using ONLY years < `year`."""
    y_idx = year - START_YEAR
    if y_idx <= 0:
        raise ValueError(f"Need at least one prior year before {year}")

    history = counts[:y_idx]
    self_avg = history.sum(axis=0) / float(y_idx)
    self_last1 = counts[y_idx - 1]
    self_last5 = counts[max(0, y_idx - 5):y_idx].sum(axis=0)

    nbr250_avg = w_local @ self_avg
    nbr250_last1 = w_local @ self_last1
    nbr250_last5 = w_local @ self_last5

    nbr700_avg = w_regional @ self_avg
    nbr700_last1 = w_regional @ self_last1
    nbr700_last5 = w_regional @ self_last5

    return np.column_stack(
        [
            self_avg,
            self_last1,
            self_last5,
            nbr250_avg,
            nbr250_last1,
            nbr250_last5,
            nbr700_avg,
            nbr700_last1,
            nbr700_last5,
        ]
    ).astype(np.float32)


def build_split(
    counts: np.ndarray,
    target_years: list[int],
    w_local: sparse.csr_matrix,
    w_regional: sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack (features, binary target, year) for a list of target years."""
    xs, ys, yrs = [], [], []
    for yr in target_years:
        y_idx = yr - START_YEAR
        xs.append(build_features_for_year(counts, yr, w_local, w_regional))
        ys.append((counts[y_idx] > 0).astype(np.int8))
        yrs.append(np.full(N_CELLS, yr, dtype=np.int16))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(yrs)


def compute_top_k_capture(
    y_true: np.ndarray,
    scores: np.ndarray,
    years: np.ndarray,
    fraction: float = TOP_FRACTION,
) -> float:
    """
    Percentage of actual earthquake-hit cells that fall inside the top `fraction`
    highest-ranked cells of the global map each year (aggregated across test years).
    """
    k_per_year = max(1, int(round(N_CELLS * fraction)))
    total_hits = 0
    captured_hits = 0

    for yr in np.unique(years):
        mask = years == yr
        yt = y_true[mask]
        sc = scores[mask]
        # Deterministic tie-breaking via mergesort after descending sort
        top_idx = np.argsort(-sc, kind="mergesort")[:k_per_year]
        total_hits += int(yt.sum())
        captured_hits += int(yt[top_idx].sum())

    return 100.0 * captured_hits / max(1, total_hits)


def compute_global_top_k_capture(
    y_true: np.ndarray,
    scores: np.ndarray,
    fraction: float = TOP_FRACTION,
) -> float:
    """Pooled top-5% capture across all (cell, year) test observations."""
    k = max(1, int(round(len(y_true) * fraction)))
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return 100.0 * float(y_true[top_idx].sum()) / max(1.0, float(y_true.sum()))


def export_earthquakes(df: pd.DataFrame) -> tuple[dict, dict, list[dict]]:
    """Group all M5.5+ earthquakes by year and extract major historic quakes."""
    by_year: dict[str, list[dict]] = {str(y): [] for y in range(START_YEAR, END_YEAR + 1)}
    yearly_counts: dict[str, int] = {str(y): 0 for y in range(START_YEAR, END_YEAR + 1)}
    major_quakes: list[dict] = []

    for row in df.itertuples(index=False):
        yr_str = str(row.year)
        entry = {
            "lat": round(float(row.latitude), 3),
            "lng": round(float(row.longitude), 3),
            "mag": round(float(row.mag), 1),
            "depth": round(float(row.depth), 1),
            "place": row.place,
            "year": int(row.year),
            "time": row.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        by_year[yr_str].append(entry)
        yearly_counts[yr_str] += 1
        if entry["mag"] >= 8.0:
            major_quakes.append(entry)

    major_quakes.sort(key=lambda q: (-q["mag"], q["year"]))

    # Also store top event per year for callout labels
    yearly_top: dict[str, dict] = {}
    for yr_str, events in by_year.items():
        if events:
            top = max(events, key=lambda q: q["mag"])
            yearly_top[yr_str] = top

    payload = {
        "years": by_year,
        "yearly_top": yearly_top,
        "major_quakes": major_quakes,
    }
    return payload, yearly_counts, major_quakes


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = locate_dataset()
    df = load_and_clean(csv_path)

    lat_centers, lng_centers = build_grid_coordinates()
    counts, _ = build_count_matrix(df)
    active_historical_cells = int((counts.sum(axis=0) > 0).sum())
    print(f"Grid: {N_LAT} × {N_LNG} = {N_CELLS:,} cells ({active_historical_cells:,} with ≥1 quake in 1990–2026)")

    print("Building sparse Haversine smoothing kernels (250 km & 700 km)...")
    w_local = build_sparse_kernel(lat_centers, lng_centers, radius_km=RADIUS_LOCAL_KM, sigma_km=125.0)
    w_regional = build_sparse_kernel(lat_centers, lng_centers, radius_km=RADIUS_REGIONAL_KM, sigma_km=350.0)

    print(f"Constructing backward-looking features: train {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]}, test {TEST_YEARS[0]}–{TEST_YEARS[-1]}...")
    X_train, y_train, _ = build_split(counts, TRAIN_YEARS, w_local, w_regional)
    X_test, y_test, yrs_test = build_split(counts, TEST_YEARS, w_local, w_regional)

    print(f"  Train rows: {len(y_train):,} | positive cells: {int(y_train.sum()):,} ({100*y_train.mean():.2f}%)")
    print(f"  Test rows:  {len(y_test):,} | positive cells: {int(y_test.sum()):,} ({100*y_test.mean():.2f}%)")

    # Fit compact HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=90, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate model vs. historical average baseline on 2018–2025
    model_probs = model.predict_proba(X_test)[:, 1]
    baseline_scores = X_test[:, 0]  # self_avg up to year - 1

    model_auc = float(roc_auc_score(y_test, model_probs))
    baseline_auc = float(roc_auc_score(y_test, baseline_scores))

    model_top5 = compute_top_k_capture(y_test, model_probs, yrs_test, TOP_FRACTION)
    baseline_top5 = compute_top_k_capture(y_test, baseline_scores, yrs_test, TOP_FRACTION)
    model_top5_pooled = compute_global_top_k_capture(y_test, model_probs, TOP_FRACTION)
    baseline_top5_pooled = compute_global_top_k_capture(y_test, baseline_scores, TOP_FRACTION)

    print("\n=== HONEST OUT-OF-SAMPLE EVALUATION (2018–2025, partial 2026 excluded) ===")
    print(f"  HistGradientBoostingClassifier (max_iter=90):")
    print(f"    ROC AUC:              {model_auc:.4f}")
    print(f"    Top 5% Capture (yr):  {model_top5:.2f}%")
    print(f"    Top 5% Capture (all): {model_top5_pooled:.2f}%")
    print(f"  Baseline (historical avg/yr up to year - 1):")
    print(f"    ROC AUC:              {baseline_auc:.4f}")
    print(f"    Top 5% Capture (yr):  {baseline_top5:.2f}%")
    print(f"    Top 5% Capture (all): {baseline_top5_pooled:.2f}%")
    print(f"  Delta (Model - Baseline):")
    print(f"    ROC AUC:              {model_auc - baseline_auc:+.4f}")
    print(f"    Top 5% Capture (yr):  {model_top5 - baseline_top5:+.2f} pp\n")

    # Forecast 2026 risk strictly using 1990–2025 history
    X_forecast = build_features_for_year(counts, FORECAST_YEAR, w_local, w_regional)
    risk_2026 = model.predict_proba(X_forecast)[:, 1]

    # Sanity-check 2026 forecast against actual 2026 partial-year activity (for console transparency only)
    y_2026_obs = (counts[FORECAST_YEAR - START_YEAR] > 0).astype(np.int8)
    obs_2026_auc = float(roc_auc_score(y_2026_obs, risk_2026))
    obs_2026_top5 = compute_top_k_capture(
        y_2026_obs, risk_2026, np.full(N_CELLS, FORECAST_YEAR, dtype=np.int16), TOP_FRACTION
    )
    print(f"Reference check on {FORECAST_YEAR} partial/observed data (NOT in test metrics):")
    print(f"  ROC AUC: {obs_2026_auc:.4f} | Top 5% Capture: {obs_2026_top5:.2f}% | Max cell risk: {risk_2026.max()*100:.1f}%")

    # Keep active/non-zero cells (filter out flat ocean background floor)
    min_prob_floor = float(np.percentile(risk_2026, 70))
    risk_threshold = max(0.005, round(min_prob_floor, 4))
    active_mask = (risk_2026 >= risk_threshold) | (X_forecast[:, 0] > 0) | (X_forecast[:, 3] > 0)
    risk_cells = []
    for idx in np.where(active_mask)[0]:
        risk_cells.append(
            {
                "lat": round(float(lat_centers[idx]), 2),
                "lng": round(float(lng_centers[idx]), 2),
                "risk": round(float(risk_2026[idx]), 4),
            }
        )
    risk_cells.sort(key=lambda c: -c["risk"])

    print(f"Exporting {len(risk_cells):,} active cells to risk_grid.json (threshold >= {risk_threshold:.4f})")

    # Export earthquakes grouped by year
    eq_payload, yearly_counts, major_quakes = export_earthquakes(df)

    # Risk distribution percentiles for UI legend ticks
    risk_max = float(risk_2026.max())
    risk_p95 = float(np.percentile(risk_cells and [c["risk"] for c in risk_cells] or [0.0], 95))
    risk_p50 = float(np.percentile(risk_cells and [c["risk"] for c in risk_cells] or [0.0], 50))

    metrics = {
        "model_name": "HistGradientBoostingClassifier",
        "model_params": {"max_iter": 90, "random_state": 42},
        "features": FEATURE_NAMES,
        "grid_degrees": LAT_STEP,
        "total_cells": N_CELLS,
        "active_risk_cells": len(risk_cells),
        "total_earthquakes": int(len(df)),
        "total_earthquakes_through_2025": int((df["year"] <= 2025).sum()),
        "major_quakes_m8_plus": len(major_quakes),
        "data_start_year": START_YEAR,
        "data_end_year": END_YEAR,
        "train_years": [TRAIN_YEARS[0], TRAIN_YEARS[-1]],
        "test_years": [TEST_YEARS[0], TEST_YEARS[-1]],
        "forecast_year": FORECAST_YEAR,
        "model": {
            "roc_auc": round(model_auc, 4),
            "top5_capture_pct": round(model_top5, 1),
            "top5_capture_pooled_pct": round(model_top5_pooled, 1),
        },
        "baseline": {
            "name": "historical avg/yr up to year - 1",
            "roc_auc": round(baseline_auc, 4),
            "top5_capture_pct": round(baseline_top5, 1),
            "top5_capture_pooled_pct": round(baseline_top5_pooled, 1),
        },
        "risk_summary": {
            "min": 0.0,
            "p50": round(risk_p50, 4),
            "p95": round(risk_p95, 4),
            "max": round(risk_max, 4),
            "threshold": risk_threshold,
        },
        "yearly_counts": yearly_counts,
        "test_hit_cells": int(y_test.sum()),
        "train_hit_cells": int(y_train.sum()),
    }

    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "risk_grid.json").write_text(json.dumps(risk_cells), encoding="utf-8")
    (OUTPUT_DIR / "earthquakes_by_year.json").write_text(json.dumps(eq_payload), encoding="utf-8")

    print(f"Saved JSON assets to {OUTPUT_DIR.relative_to(ROOT)}/:")
    for fname in ["metrics.json", "risk_grid.json", "earthquakes_by_year.json"]:
        size_kb = (OUTPUT_DIR / fname).stat().st_size / 1024.0
        print(f"  - {fname} ({size_kb:,.1f} KB)")


if __name__ == "__main__":
    main()

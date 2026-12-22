# Global Earthquake Risk Forecast (M5.5+)

An AI-powered annual seismic risk forecast and interactive 3D globe built with Python (`scikit-learn`), `pandas`, and `Globe.gl`.

![Global Earthquake Risk Forecast Dashboard](assets/dashboard-preview.png)

> **Important Scientific Framing:** This project produces an **annual seismic risk forecast** — the estimated probability that a 2° × 2° cell will experience at least one M5.5+ earthquake during a given year. It is **NOT** a deterministic prediction of the exact day, time, or epicenter of an earthquake.

---

## Features

- **End-to-End Temporal ML Pipeline (`train_model.py`):** Loads USGS earthquake records, filters strictly to natural tectonic earthquakes (`type == 'earthquake'`), aggregates events onto a global 2° × 2° grid, computes Haversine-smoothed spatial features, trains a `HistGradientBoostingClassifier`, and exports clean JSON artifacts.
- **Interactive 3D Globe Dashboard (`index.html`, `styles.css`, `app.js`):**
  - Dark scientific terminal aesthetic with `JetBrains Mono` typography and crisp continent outlines (`world-atlas` TopoJSON).
  - Smooth blue → cyan → yellow → orange → red **2026 AI Risk Heatmap** overlay aligned directly onto the 3D sphere.
  - Magnitude-scaled **3D earthquake spikes** and **pulsing seismic rings** animated from **1990 to 2026**.
  - **Floating callout cards** with thin white leader lines tracking the largest earthquake(s) in each active year (e.g., 2004 M9.1 Sumatra-Andaman, 2006 M8.3 Kuril Islands, 2011 M9.1 Tohoku).
  - Orbital progress arc, auto-rotation (pauses on drag/hover), play/pause & speed controls, year scrubber, quick-jump buttons, heatmap toggle, live cumulative stats, animated forecast-loop snippet, and clickable annual activity bar chart.

---

## Methodology & Features

- **Dataset:** USGS M5.5+ global earthquake catalog (`1990–2026`), filtered strictly to `type == 'earthquake'` — **18,155 events** (excluding 18 nuclear explosions and 1 volcanic eruption).
- **Spatial Grid:** Global **2° × 2°** latitude/longitude grid (**90 × 180 = 16,200 cells**; 1,752 cells experienced at least one M5.5+ event in 1990–2026, and **4,451** active cells are exported to the risk heatmap).
- **Strictly Backward-Looking Features (No Data Leakage):** For every `(cell, year)`, features use **only earlier years (`< year`)**:
  - Cell history: historical average quakes/year, count in `year - 1`, count in the last 5 years.
  - Local spatial smoothing (~**250 km** Haversine Gaussian kernel): smoothed avg/year, last year, and last 5 years.
  - Regional spatial smoothing (~**700 km** Haversine Gaussian kernel): smoothed avg/year, last year, and last 5 years.
- **Temporal Train/Test Split (No Random Splitting):**
  - **Train:** `2000–2014` (`243,000` cell-years, `4,105` positive cells)
  - **Test:** `2018–2025` (`129,600` cell-years, `2,114` positive cells; partial year `2026` excluded from test metrics)
  - **Gap:** `2015–2017` separates train and test windows to avoid rolling-window overlap.
- **Model:** `sklearn.ensemble.HistGradientBoostingClassifier(max_iter=90, random_state=42)`.
- **Forecast Output:** `2026` annual risk probabilities per cell generated strictly from `1990–2025` history (max predicted cell risk: **86.3%**).

---

## Honest Evaluation Results (2018–2025 Out-of-Sample)

All metrics below are loaded directly from [`public/data/metrics.json`](public/data/metrics.json) and evaluated on unseen future years (`2018–2025`, partial year `2026` excluded):

| Metric | HistGradientBoosting (`max_iter=90`) | Historical-Avg Baseline | Delta (Model − Baseline) |
| :--- | :---: | :---: | :---: |
| **ROC AUC** | **0.9706** | 0.9461 | **+0.0245** |
| **Top 5% Capture Rate** (per year) | **79.0%** | 80.0% | −1.0 pp |
| **Top 5% Capture Rate** (pooled) | **79.1%** | 79.8% | −0.7 pp |

**Why the baseline comparison matters:**
Comparing against a naive historical-average baseline (ranking cells purely by their average quakes/year up to `year - 1`) proves there is **zero temporal leakage** and enforces realistic scientific evaluation. Spatially smoothed neighbor features significantly improve overall ranking across quiet and boundary fault zones (**+0.0245 ROC AUC**), while the compact binned gradient-boosting model trails the exact continuous historical average slightly at the extreme Top 5% cutoff (**−1.0 pp**).

---

## Project Structure

```text
earthquake-risk-forecast/
├── assets/
│   └── dashboard-preview.png       # Live 3D dashboard preview
├── data/
│   └── query.csv                   # USGS M5.5+ catalog (1990–2026)
├── public/
│   ├── data/
│   │   ├── metrics.json            # Model vs. baseline metrics & annual counts
│   │   ├── risk_grid.json          # Active 2°×2° 2026 risk probabilities
│   │   └── earthquakes_by_year.json# M5.5+ catalog grouped by year
│   └── vendor/                     # Local fallback bundles for offline resilience
├── train_model.py                  # Temporal ML pipeline & JSON exporter
├── index.html                      # Dashboard layout
├── styles.css                      # Dark scientific terminal theme
├── app.js                          # Globe.gl 3D visualization & playback logic
├── .gitignore
└── README.md
```

---

## How to Run Locally

1. **Install Python dependencies:**
   ```bash
   pip install pandas numpy scikit-learn scipy
   ```

2. **Train the model and generate forecast JSON assets:**
   ```bash
   python train_model.py
   ```
   *(Pre-generated assets are already committed under `public/data/`, so you can also skip straight to step 3 if you just want to explore the dashboard.)*

3. **Start a local HTTP server** (required so `fetch()` loads JSON without CORS errors):
   ```bash
   python -m http.server 8000
   ```

4. **Open in your browser:**
   ```text
   http://localhost:8000
   ```

> **Static Hosting:** Because `public/data/`, `public/vendor/`, and `assets/` are committed, this project can be deployed directly to **GitHub Pages** or **Vercel** with zero build step.

---

## References

- [USGS Earthquake Search](https://earthquake.usgs.gov/earthquakes/search/)
- [USGS FDSN Event API](https://earthquake.usgs.gov/fdsnws/event/1/)
- [scikit-learn `HistGradientBoostingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)
- [Globe.gl 3D Earth](https://github.com/vasturiano/globe.gl)
- [USGS FAQ: Can you predict earthquakes?](https://www.usgs.gov/faqs/can-you-predict-earthquakes)

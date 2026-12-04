# IPL 2027 Mini-Auction Price Predictor

**Live App:** [ipl-2027-auction-price-predictor.streamlit.app](https://ipl-2027-auction-price-predictor.streamlit.app)

Supervised ML pipeline and Streamlit lookup app for the IPL 2027 mini-auction (282 shortlisted players across 39 sets, 66 available slots, 25 overseas slots).

## Pipeline Overview

* **Data Engineering (`multi_league_stats.py`):** Aggregates 2021–2026 T20 match logs across IPL, SMAT, ILT20, T20I, SA20, BBL, and CPL into weighted player impact metrics.
* **Model & Auction Simulation (`train_auction_price.py`):** Two-stage `RandomForestClassifier` + `HistGradientBoostingRegressor` (2026 holdout RMSE: Rs 4.12 Cr, Spearman $\rho$ = 0.651) with sequential set-by-set franchise purse and overseas cap enforcement.
* **Web App (`app.py`):** Streamlit search interface for player-level auction status, buyer, and price lookup alongside full squad and purse breakdowns.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py

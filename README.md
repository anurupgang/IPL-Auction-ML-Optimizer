# IPL 2027 Auction Price Prediction — Supervised Machine Learning Pipeline

An end-to-end Supervised Machine Learning project built with `scikit-learn` and `Streamlit` to predict player selection probability and clearing valuations for the IPL 2027 Mini-Auction across the official 282-player shortlist.

## Methodology
1. **Multi-League Feature Engineering (`multi_league_stats.py`):** Aggregates 2026 T20 performance across IPL, SMAT, ILT20, T20Is, SA20, BBL, and CPL using experience-tiered weighting (`0_IPL`, `<20 IPL`, `20–80 IPL`, `>80 IPL`).
2. **Two-Stage Supervised ML (`train_auction_price.py`):**
   - **Stage 1 (Classification):** `RandomForestClassifier` trained on `2021–2026` auction outcomes to estimate `SOLD` vs. `UNSOLD` probability.
   - **Stage 2 (Regression):** `HistGradientBoostingRegressor` trained on `log1p`-transformed winning bids with dynamic role-scarcity features, validated via a leak-free 2026 holdout backtest (`RMSE: ₹4.12 Cr`, Spearman $\rho = 0.651$).
3. **Interactive Deployment (`app.py`):** Streamlit dashboard displaying predicted clearing prices, franchise purse allocations, and an interactive ML feature estimator.

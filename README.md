# IPL 2027 Mini-Auction Price Predictor

Supervised ML pipeline and Streamlit lookup app for the IPL 2027 mini-auction (282 shortlisted players across 39 sets, 66 available slots, 25 overseas slots).

## Pipeline Overview
- **Data Engineering ()**: Aggregates 2021-2026 T20 match logs across IPL, SMAT, ILT20, T20I, SA20, BBL, and CPL into weighted player impact metrics.
- **Model & Auction Simulation ()**: Two-stage  +  (2026 holdout RMSE: Rs 4.12 Cr, Spearman rho = 0.651) with sequential set-by-set franchise purse and overseas cap enforcement.
- **Web App ()**: Streamlit search interface for player-level auction status, buyer, and price lookup alongside full squad and purse breakdowns.

## Run Locally


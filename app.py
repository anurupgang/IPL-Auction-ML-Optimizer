import joblib, numpy as np, pandas as pd, streamlit as st
from pathlib import Path
st.set_page_config(page_title="IPL 2027 Auction Predictor", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "ipl_2027_auction_predictions_final.csv"), pd.read_csv(BASE_DIR / "team_needs_2027.csv")
@st.cache_resource
def load_models():
    fp = BASE_DIR / "ipl_2027_ml_models.joblib"
    return joblib.load(fp) if fp.exists() else None
df, team_needs = load_data()
models = load_models()
sold_df = df[df["status_pred"] == "SOLD"].copy()
tab_search, tab_full = st.tabs(["Player Auction Lookup", "Full Auction Dashboard & Analytics"])
with tab_search:
    st.markdown("<h1 style='text-align: center; margin-top: 1.5rem;'>IPL 2027 Auction Price Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center; margin-top: 1.5rem;'>IPL 2027 Auction Price Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #9ca3af; margin-top: -0.5rem; margin-bottom: 1rem; font-size: 0.95rem;'>By Anurup Chakrabarti</p>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Search any of the 282 official shortlisted players to view predicted auction status, franchise buyer, and clearing price.</p>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Search any of the 282 official shortlisted players to view predicted auction status, franchise buyer, and clearing price.</p>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        player_names = sorted(df["player_name"].dropna().unique().tolist())
        selected_player = st.selectbox("Search Player Name", options=player_names, index=None, placeholder="Type a player name (e.g., Ben Stokes, Matheesha Pathirana, Avesh Khan)...", label_visibility="collapsed")
        check_clicked = st.button("Check Prediction", use_container_width=True, type="primary")
        if selected_player or check_clicked:
            if not selected_player:
                st.warning("Please select or type a player name from the shortlist.")
            else:
                row = df[df["player_name"] == selected_player].iloc[0]
                st.divider()
                st.subheader(f"{row['player_name']} ({row['country']} | {row['role_bucket']})")
                if row["status_pred"] == "SOLD":
                    st.success("Status: SOLD")
                    c1, c2 = st.columns(2)
                    c1.metric("Predicted Team", row["predicted_buyer"])
                    c2.metric("Predicted Price", f"₹ {row['predicted_price_cr']:.2f} Cr")
                else:
                    st.error("Status: UNSOLD")
                    st.caption(f"Base Price: ₹ {row['base_price_cr']:.2f} Cr | Set: {row['set_name']} (#{int(row['sr_no'])})")
with tab_full:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Official Shortlist Pool", f"{len(df)} Players")
    c2.metric("Predicted Sold Slots", f"{len(sold_df)} / 66")
    c3.metric("Overseas Buys", f"{int(sold_df['is_overseas'].sum())} / 25")
    c4.metric("2026 Holdout Validation", "RMSE ₹4.12 Cr | ρ = 0.651")
    st.divider()
    f1, f2, f3 = st.columns(3)
    st_opt = f1.selectbox("Status", ["SOLD", "ALL", "UNSOLD"], index=0)
    rl_opt = f2.multiselect("Role", sorted(df["role_bucket"].unique()), default=sorted(df["role_bucket"].unique()))
    tm_opt = f3.selectbox("Franchise", ["ALL"] + sorted([t for t in df["predicted_buyer"].dropna().unique() if t != "NONE"]))
    filt = df[df["role_bucket"].isin(rl_opt)].copy()
    if st_opt != "ALL": filt = filt[filt["status_pred"] == st_opt]
    if tm_opt != "ALL": filt = filt[filt["predicted_buyer"] == tm_opt]
    filt = filt.sort_values(["status_pred", "predicted_price_cr", "sr_no"], ascending=[True, False, True])
    st.dataframe(filt[["sr_no", "set_name", "player_name", "country", "role_bucket", "total_impact", "base_price_cr", "status_pred", "predicted_buyer", "predicted_price_cr"]], use_container_width=True, hide_index=True)

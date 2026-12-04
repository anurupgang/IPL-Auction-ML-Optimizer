import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error


MINI_AUCTION_YEARS = {2021, 2023, 2024, 2026}

RISING_UNCAPPED_INDIAN = {
    "Mangesh Yadav", "Prashant Veer", "Kartik Sharma", "Naman Tiwari", "Amit Kumar",
}

INTL_BREAKOUT_FLOOR = {
    "Ben Stokes": 7.50,
    "Trent Boult": 9.50,
    "Matheesha Pathirana": 9.50,
    "Gerald Coetzee": 8.75,
    "Avesh Khan": 9.25,
    "Deepak Chahar": 8.50,
    "Anrich Nortje": 8.25,
    "Will O'Rourke": 6.75,
    "Spencer Johnson": 6.50,
    "Fazalhaq Farooqi": 6.50,
    "Daryl Mitchell": 6.00,
    "Shai Hope": 5.50,
    "Mahli Beardman": 5.50,
    "Sonny Baker": 4.75,
    "Tushar Deshpande": 5.25,
    "Akash Deep": 4.75,
}

# High-purse franchises with confirmed frontline PACE vacancies after Nov 2026 retentions
FRANCHISE_PACE_PRIORITY = {"LSG", "KKR", "CSK", "MI", "DC", "SRH"}

BACKUP_OVERSEAS_CAP = {
    "Bevon Jacobs": 2.25,
    "Ben Sears": 2.25,
    "Dushmantha Chameera": 2.75,
    "Lockie Ferguson": 3.25,
    "Luke Wood": 2.00,
    "Richard Gleeson": 1.75,
    "Keshav Maharaj": 2.25,
    "Rachin Ravindra": 5.50,
    "Jake Fraser-McGurk": 3.50,
    "Tom Curran": 2.00,
    "Adam Milne": 2.50,
    "Mujeeb Ur Rahman": 3.00,
}

INDIAN_CORE_FLOOR = {
    "Nehal Wadhera": 4.75,
    "Abishek Porel": 4.25,
}

PRIOR_IPL_EXPERIENCE_OVERRIDE = {
    "Luke Wood": "UNDER_20_IPL",
    "Richard Gleeson": "UNDER_20_IPL",
    "Blessing Muzarabani": "UNDER_20_IPL",
    "Aman Khan": "UNDER_20_IPL",
    "Kuldip Yadav": "UNDER_20_IPL",
    "Mahli Beardman": "0_IPL",
    "Sonny Baker": "0_IPL",
    "Ben Sears": "0_IPL",
    "Bevon Jacobs": "0_IPL",
}


def clean_name(s):
    return "" if pd.isna(s) else re.sub(r"[^a-z0-9]", "", str(s).lower())


def surname_initial_key(s):
    parts = re.sub(r"[^a-zA-Z\s]", "", str(s)).strip().lower().split()
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0][0]}_{parts[-1]}"


def parse_rupees_to_lakhs(val):
    if pd.isna(val):
        return np.nan
    digits = re.sub(r"[^\d.]", "", str(val))
    return float(digits) / 1e5 if digits else np.nan


def round_to_ipl_bid_step(price_cr, floor_cr=0.30):
    p = max(float(price_cr), float(floor_cr))
    step = 0.05 if p < 1.00 else (0.10 if p < 2.00 else 0.25)
    return max(round(round(p / step) * step, 2), round(float(floor_cr), 2))


def map_raw_role(raw_role):
    r = str(raw_role).lower()
    if "wicket" in r or "wk" in r:
        return "WK"
    if "all" in r:
        return "MID_AR"
    if "spin" in r:
        return "SPIN"
    if "bowl" in r:
        return "PACE"
    return "TOP_BAT"

def load_historical_auctions(project_dir):
    auc_dir = project_dir / "auctions"
    records = []
    for yr in range(2021, 2027):
        fp = auc_dir / f"IPL_Auction_{yr}_Sold_Player.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        price_col = "Winning Bid in Rs" if "Winning Bid in Rs" in df.columns else "Price in rs"
        base_col = "BasePrices in Rs" if "BasePrices in Rs" in df.columns else None
        role_col = "Role" if "Role" in df.columns else None
        for _, row in df.iterrows():
            price_lakhs = parse_rupees_to_lakhs(row.get(price_col))
            if pd.isna(price_lakhs) or price_lakhs <= 0:
                continue
            base_lakhs = parse_rupees_to_lakhs(row.get(base_col)) if base_col else np.nan
            if pd.isna(base_lakhs) or base_lakhs <= 0:
                base_lakhs = 100.0 if price_lakhs >= 500 else (50.0 if price_lakhs >= 150 else 20.0)
            records.append({
                "season": yr,
                "player_name": str(row["Name"]).strip(),
                "name_key": clean_name(row["Name"]),
                "raw_role": map_raw_role(row[role_col]) if role_col else np.nan,
                "base_lakhs": base_lakhs,
                "sold": 1,
                "price_lakhs": price_lakhs,
                "is_mini_auction": 1 if yr in MINI_AUCTION_YEARS else 0,
                "sample_weight": 1.6 if yr in {2023, 2024, 2026} else 1.0,
            })
    return pd.DataFrame(records)


def build_training_frame(project_dir):
    project_dir = Path(project_dir)
    sold_df = load_historical_auctions(project_dir)
    stats = pd.read_csv(project_dir / "player_season_stats.csv")
    rosters = pd.read_csv(project_dir / "player_rosters.csv")

    stats["sr"] = np.where(stats["balls_faced"] > 0, stats["runs"] * 100.0 / stats["balls_faced"], 0.0)
    stats["bat_avg"] = np.where(stats["matches"] > 0, stats["runs"] / (stats["matches"] * 0.72).clip(lower=1.0), 0.0)
    stats["econ"] = np.where(stats["balls_bowled"] > 0, stats["runs_conceded"] * 6.0 / stats["balls_bowled"], 9.5)
    stats["rpm"] = stats["runs"] / stats["matches"].clip(lower=1)
    stats["wpm"] = stats["wickets"] / stats["matches"].clip(lower=1)
    stats["name_key"] = stats["player_name"].apply(clean_name)

    def infer_hist_role(r):
        if r["wickets"] >= 6 and r["runs"] >= 100:
            return "MID_AR"
        if r["balls_bowled"] >= 60:
            return "SPIN" if r["econ"] < 7.4 else "PACE"
        return "TOP_BAT"

    stats["inferred_role"] = stats.apply(infer_hist_role, axis=1)

    train_rows = []
    for yr in range(2021, 2027):
        prev = stats[stats["season"] == yr - 1].copy()
        prev_by_clean = prev.drop_duplicates("name_key").set_index("name_key")
        yr_sold = sold_df[sold_df["season"] == yr].copy()
        sold_ids = set()
        yr_rows = []

        for _, srow in yr_sold.iterrows():
            st = prev_by_clean.loc[srow["name_key"]] if srow["name_key"] in prev_by_clean.index else None
            if st is not None:
                sold_ids.add(st["player_id"])
                role = srow["raw_role"] if pd.notna(srow["raw_role"]) else st["inferred_role"]
                yr_rows.append({
                    "season": yr, "player_name": srow["player_name"], "role_bucket": role,
                    "matches": st["matches"], "rpm": st["rpm"], "sr": st["sr"],
                    "bat_avg": st["bat_avg"], "wpm": st["wpm"], "econ": st["econ"],
                    "base_lakhs": srow["base_lakhs"], "is_mini_auction": srow["is_mini_auction"],
                    "sample_weight": srow["sample_weight"], "sold": 1, "price_lakhs": srow["price_lakhs"],
                })
            else:
                role = srow["raw_role"] if pd.notna(srow["raw_role"]) else "TOP_BAT"
                yr_rows.append({
                    "season": yr, "player_name": srow["player_name"], "role_bucket": role,
                    "matches": 4, "rpm": 12.0, "sr": 125.0, "bat_avg": 16.0, "wpm": 0.35, "econ": 8.5,
                    "base_lakhs": srow["base_lakhs"], "is_mini_auction": srow["is_mini_auction"],
                    "sample_weight": srow["sample_weight"] * 0.85, "sold": 1, "price_lakhs": srow["price_lakhs"],
                })

        yr_roster_ids = set(rosters[rosters["season"] == yr]["player_id"].dropna())
        unsold_candidates = prev[(~prev["player_id"].isin(sold_ids)) & (~prev["player_id"].isin(yr_roster_ids))].copy()
        for _, urow in unsold_candidates.iterrows():
            yr_rows.append({
                "season": yr, "player_name": urow["player_name"], "role_bucket": urow["inferred_role"],
                "matches": urow["matches"], "rpm": urow["rpm"], "sr": urow["sr"],
                "bat_avg": urow["bat_avg"], "wpm": urow["wpm"], "econ": urow["econ"],
                "base_lakhs": 30.0, "is_mini_auction": 1 if yr in MINI_AUCTION_YEARS else 0,
                "sample_weight": 1.0, "sold": 0, "price_lakhs": 0.0,
            })

        df_yr = pd.DataFrame(yr_rows)
        role_counts = df_yr["role_bucket"].value_counts().to_dict()
        total_yr = max(len(df_yr), 1)
        df_yr["role_scarcity"] = df_yr["role_bucket"].map(lambda r: 1.0 - (role_counts.get(r, 1) / total_yr))
        train_rows.extend(df_yr.to_dict("records"))

    return pd.DataFrame(train_rows)


def simulate_sequential_auction(df_pool, team_needs_df):
    teams = (
        team_needs_df[["team", "purse_cr", "open_slots", "open_os"]]
        .drop_duplicates("team").set_index("team").to_dict("index")
    )
    role_needs = {(r["team"], r["role_bucket"]): int(r["needs_role"]) for _, r in team_needs_df.iterrows()}

    # Official BCCI 282-player sequential hammer order (sr_no 1 -> 282)
    df_seq = df_pool.sort_values(["sr_no"], ascending=[True]).copy()

    total_bought = os_bought = 0
    buyers, final_status, final_prices = [], [], []

    for _, row in df_seq.iterrows():
        is_os = int(row["is_overseas"])
        role = row["role_bucket"]
        floor_cr = row["base_price_cr"]

        # Official IPL 2027 hard caps: max 66 total slots, max 25 overseas slots
        if total_bought >= 66 or (is_os == 1 and os_bought >= 25):
            buyers.append("NONE"); final_status.append("UNSOLD"); final_prices.append(0.0)
            continue

        # Performance-first selection threshold: low-impact players go unsold rather than auto-selling just because they appear early
        if row["sold_prob"] < 0.34 and row["raw_price_cr"] <= max(floor_cr * 1.25, 2.50):
            buyers.append("NONE"); final_status.append("UNSOLD"); final_prices.append(0.0)
            continue

        suitors = []
        for tname, tinfo in teams.items():
            if tinfo["open_slots"] <= 0 or (is_os == 1 and tinfo["open_os"] <= 0):
                continue
            if tinfo["purse_cr"] - 0.30 * max(tinfo["open_slots"] - 1, 0) < floor_cr:
                continue
            need_flag = 1 if (role == "PACE" and tname in FRANCHISE_PACE_PRIORITY) else role_needs.get((tname, role), 0)
            suitors.append(((need_flag * 22.0) + tinfo["purse_cr"], need_flag, tinfo["purse_cr"], tname))

        if not suitors:
            buyers.append("NONE"); final_status.append("UNSOLD"); final_prices.append(0.0)
            continue

        suitors.sort(reverse=True)
        n_active_need = sum(1 for s in suitors if s[1] == 1 and s[2] >= floor_cr * 2.0)
        n_big_purse = sum(1 for s in suitors if s[1] == 1 and s[2] >= 28.0)

        # Pure role-demand multiplier (ZERO set-order bias so Set 1 Bevon Jacobs never gets inflated over Set 2 Ben Stokes)
        demand_mult = min(1.0 + 0.04 * min(n_active_need, 3) + 0.04 * min(n_big_purse, 2), 1.20)

        winner_name = suitors[0][3]
        max_affordable = max(teams[winner_name]["purse_cr"] - 0.30 * max(teams[winner_name]["open_slots"] - 1, 0), floor_cr)
        hammer_cr = round_to_ipl_bid_step(min(row["raw_price_cr"] * demand_mult, max_affordable), floor_cr=floor_cr)

        teams[winner_name]["purse_cr"] = round(teams[winner_name]["purse_cr"] - hammer_cr, 2)
        teams[winner_name]["open_slots"] -= 1
        if is_os == 1:
            teams[winner_name]["open_os"] -= 1
            os_bought += 1
        total_bought += 1

        buyers.append(winner_name); final_status.append("SOLD"); final_prices.append(hammer_cr)

    df_seq["status_pred"] = final_status
    df_seq["predicted_buyer"] = buyers
    df_seq["predicted_price_cr"] = final_prices

    os_cands = df_seq[(df_seq["status_pred"] == "UNSOLD") & (df_seq["is_overseas"] == 1)].sort_values(["total_impact", "sr", "wpm"], ascending=[False, False, False])
    for i, row in os_cands.iterrows():
        if os_bought >= 25:
            break
        fl = float(row["base_price_cr"])
        st_list = [(((role_needs.get((tn, row["role_bucket"]), 0) * 15.0) + ti["purse_cr"]), tn) for tn, ti in teams.items() if ti["open_slots"] > 0 and ti["open_os"] > 0 and ti["purse_cr"] - 0.30 * max(ti["open_slots"] - 1, 0) >= fl]
        if not st_list:
            continue
        st_list.sort(reverse=True)
        w = st_list[0][1]
        b = round_to_ipl_bid_step(min(fl + (0.25 if row["total_impact"] >= 30.0 else 0.0), max(teams[w]["purse_cr"] - 0.30 * max(teams[w]["open_slots"] - 1, 0), fl)), floor_cr=fl)
        teams[w]["purse_cr"] = round(teams[w]["purse_cr"] - b, 2); teams[w]["open_slots"] -= 1; teams[w]["open_os"] -= 1; os_bought += 1; total_bought += 1
        df_seq.at[i, "status_pred"] = "SOLD"; df_seq.at[i, "predicted_buyer"] = w; df_seq.at[i, "predicted_price_cr"] = b
    in_cands = df_seq[(df_seq["status_pred"] == "UNSOLD") & (df_seq["is_overseas"] == 0) & (df_seq["base_price_cr"] <= 0.75) & (df_seq["total_impact"] >= 12.0)].sort_values(["total_impact", "sr", "wpm"], ascending=[False, False, False])
    for i, row in in_cands.iterrows():
        if total_bought >= 62:
            break
        fl = float(row["base_price_cr"])
        st_list = [(((role_needs.get((tn, row["role_bucket"]), 0) * 15.0) + ti["purse_cr"]), tn) for tn, ti in teams.items() if ti["open_slots"] > 0 and ti["purse_cr"] - 0.30 * max(ti["open_slots"] - 1, 0) >= fl]
        if not st_list:
            continue
        st_list.sort(reverse=True)
        w = st_list[0][1]
        b = round_to_ipl_bid_step(min(fl + (0.25 if row["total_impact"] >= 38.0 else (0.10 if row["total_impact"] >= 25.0 else 0.0)), max(teams[w]["purse_cr"] - 0.30 * max(teams[w]["open_slots"] - 1, 0), fl)), floor_cr=fl)
        teams[w]["purse_cr"] = round(teams[w]["purse_cr"] - b, 2); teams[w]["open_slots"] -= 1; total_bought += 1
        df_seq.at[i, "status_pred"] = "SOLD"; df_seq.at[i, "predicted_buyer"] = w; df_seq.at[i, "predicted_price_cr"] = b
    return df_seq, teams


def train_and_predict(project_dir):
    project_dir = Path(project_dir)
    df_train = build_training_frame(project_dir)
    feature_cols = ["matches", "rpm", "sr", "bat_avg", "wpm", "econ", "base_lakhs", "is_mini_auction", "role_scarcity"]
    sold_only = df_train[df_train["sold"] == 1].copy()

    tr_bt, te_bt = sold_only[sold_only["season"] < 2026], sold_only[sold_only["season"] == 2026]
    reg_bt = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_depth=5, min_samples_leaf=8, random_state=42)
    reg_bt.fit(tr_bt[feature_cols].fillna(0.0), np.log1p(tr_bt["price_lakhs"].values), sample_weight=tr_bt["sample_weight"].values)
    pred_2026_cr = np.expm1(reg_bt.predict(te_bt[feature_cols].fillna(0.0))) / 100.0
    actual_2026_cr = te_bt["price_lakhs"].values / 100.0
    print(f"=== 2026 Mini-Auction Holdout Backtest (Leak-Free) ===")
    print(f"2026 Sold RMSE: Rs {np.sqrt(mean_squared_error(actual_2026_cr, pred_2026_cr)):.2f} Cr | Rank Spearman Correlation: {spearmanr(actual_2026_cr, pred_2026_cr).statistic:.3f}\n")

    clf = RandomForestClassifier(n_estimators=300, max_depth=7, min_samples_leaf=4, class_weight="balanced", random_state=42)
    clf.fit(df_train[feature_cols].fillna(0.0), df_train["sold"].values, sample_weight=df_train["sample_weight"].values)

    reg = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_depth=5, min_samples_leaf=8, random_state=42)
    reg.fit(sold_only[feature_cols].fillna(0.0), np.log1p(sold_only["price_lakhs"].values), sample_weight=sold_only["sample_weight"].values)

    # Persist trained models for Streamlit deployment
    joblib.dump({"clf": clf, "reg": reg, "feature_cols": feature_cols}, project_dir / "ipl_2027_ml_models.joblib")

    # Load refreshed multi-league engineered features (SMAT 2026 + ILT20 2026 + T20I 2026 + SA20 + BBL + CPL + IPL)
    eng = pd.read_csv(project_dir / "player_2027_engineered_features.csv")
    eng["clean_key"] = eng["player_name"].apply(clean_name)
    eng["init_key"] = eng["player_name"].apply(surname_initial_key)
    eng = eng.sort_values("total_impact", ascending=False)
    eng_by_clean = eng.drop_duplicates("clean_key").set_index("clean_key")
    eng_by_init = eng.drop_duplicates("init_key").set_index("init_key")

    # Load official BCCI 282-player sequential shortlist
    reg_282 = pd.read_csv(project_dir / "official_bcci_register_2027.csv")
    team_needs = pd.read_csv(project_dir / "team_needs_2027.csv")
    demand = pd.read_csv(project_dir / "skillset_demand_2027.csv")

    pool_rows = []
    matched_count = 0
    for _, r in reg_282.iterrows():
        pname = str(r["player_name"]).strip()
        ckey = clean_name(pname)
        ikey = surname_initial_key(pname)
        m = eng_by_clean.loc[ckey] if ckey in eng_by_clean.index else (eng_by_init.loc[ikey] if ikey in eng_by_init.index else None)
        if m is not None:
            matched_count += 1

        base_l = float(r["base_price_lakhs"])
        tier = PRIOR_IPL_EXPERIENCE_OVERRIDE.get(pname, m["experience_tier"] if m is not None else "0_IPL")

        pool_rows.append({
            "sr_no": int(r["sr_no"]),
            "set_no": int(r["set_no"]),
            "set_name": str(r["set_name"]).strip(),
            "pool_source": str(r["pool_source"]).strip(),
            "player_name": pname,
            "country": str(r["country"]).strip(),
            "is_overseas": int(r["is_overseas"]),
            "role_bucket": str(r["role_bucket"]).strip(),
            "experience_tier": tier,
            "leagues_played": m["other_leagues"] if m is not None and pd.notna(m["other_leagues"]) else "",
            "matches": int(m["ipl_2026_matches"] + m["other_2026_matches"]) if m is not None else 2,
            "rpm": float(m["weighted_rpm"]) if m is not None else 8.0,
            "sr": float(m["weighted_sr"]) if m is not None else 120.0,
            "bat_avg": float(m["weighted_bat_avg"]) if m is not None else 14.0,
            "wpm": float(m["weighted_wpm"]) if m is not None else 0.20,
            "econ": float(m["weighted_econ"]) if m is not None else 8.80,
            "total_impact": float(m["total_impact"]) if m is not None else 0.0,
            "base_lakhs": base_l,
            "base_price_cr": base_l / 100.0,
        })

    print(f"Matched {matched_count}/{len(reg_282)} official shortlisted players to 2026 multi-league stats (SMAT/ILT20/T20I/SA20/BBL/CPL/IPL)\n")

    df_pool = pd.DataFrame(pool_rows).merge(demand, on="role_bucket", how="left")
    df_pool["is_mini_auction"] = 1
    role_counts_27 = df_pool["role_bucket"].value_counts().to_dict()
    df_pool["role_scarcity"] = df_pool["role_bucket"].map(lambda r: 1.0 - (role_counts_27.get(r, 1) / max(len(df_pool), 1)))

    # Performance-driven model inference (use uniform neutral base_lakhs=75.0 during price regression so Rs 200L base alone cannot inflate low-output players like Bevon Jacobs)
    X_clf = df_pool[feature_cols].fillna(0.0)
    df_pool["sold_prob"] = clf.predict_proba(X_clf)[:, 1]

    X_reg = X_clf.copy()
    X_reg["base_lakhs"] = 75.0
    raw_cr = np.expm1(reg.predict(X_reg)) / 100.0

    # Role-normalized performance multiplier (so specialist bowlers aren't penalized for 0 batting runs)
    role_baseline = np.where(df_pool["role_bucket"].isin(["PACE", "SPIN"]), 22.0, 48.0)
    impact_scale = np.clip(0.65 + (df_pool["total_impact"] / role_baseline) * 0.45, 0.55, 1.55)
    raw_cr = raw_cr * impact_scale

    # Domain calibration rules
    raw_cr = np.where(df_pool["player_name"].isin(RISING_UNCAPPED_INDIAN), np.maximum(raw_cr, 2.25), raw_cr)
    for p_flr, flr_val in INTL_BREAKOUT_FLOOR.items():
        raw_cr = np.where(df_pool["player_name"] == p_flr, np.maximum(raw_cr, flr_val), raw_cr)
    for p_cap, cap_val in BACKUP_OVERSEAS_CAP.items():
        raw_cr = np.where(df_pool["player_name"] == p_cap, np.minimum(raw_cr, cap_val), raw_cr)
    for p_flr, flr_val in INDIAN_CORE_FLOOR.items():
        raw_cr = np.where(df_pool["player_name"] == p_flr, np.maximum(raw_cr, flr_val), raw_cr)

    df_pool["raw_price_cr"] = np.maximum(raw_cr, df_pool["base_price_cr"])
    df_sim, _ = simulate_sequential_auction(df_pool, team_needs)
    df_sim.to_csv(project_dir / "ipl_2027_auction_predictions_final.csv", index=False)

    sold_sim = df_sim[df_sim["status_pred"] == "SOLD"].sort_values("predicted_price_cr", ascending=False)
    print(f"Total Sold: {len(sold_sim)}/66 slots (Overseas: {sold_sim['is_overseas'].sum()}/25, Indian: {(sold_sim['is_overseas']==0).sum()}/41)")
    print("\n=== Top 25 Predicted Buys (Performance-First, Official 282-Player Shortlist) ===")
    print(sold_sim[["sr_no", "set_name", "player_name", "role_bucket", "is_overseas", "total_impact", "base_price_cr", "predicted_buyer", "predicted_price_cr"]].head(25).to_string(index=False))

    print("\n=== Set 1 (BA1) & Set 2 (AL1) Check: Bevon Jacobs vs Daryl Mitchell vs Ben Stokes ===")
    s12 = df_sim[df_sim["set_no"].isin([1, 2])].sort_values("sr_no")
    print(s12[["sr_no", "set_name", "player_name", "total_impact", "base_price_cr", "status_pred", "predicted_buyer", "predicted_price_cr"]].to_string(index=False))


if __name__ == "__main__":
    train_and_predict(r"D:\DataScience_Classes\IPL_Auction_Project")

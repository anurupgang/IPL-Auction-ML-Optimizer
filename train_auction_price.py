import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier


MINI_AUCTION_YEARS = {2020, 2021, 2023, 2024, 2026}
RETIRED_PLAYERS = {"MS Dhoni"}


def clean_name(s):
    if pd.isna(s):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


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
    if not digits:
        return np.nan
    return float(digits) / 1e5


def map_raw_role(raw_role):
    r = str(raw_role).lower()
    if "wicket" in r or "wk" in r:
        return "WK"
    if "all" in r:
        return "MID_AR"
    if "bowl" in r:
        return "PACE"
    return "TOP_BAT"


def load_historical_auctions(project_dir):
    auc_dir = project_dir / "auctions"
    records = []

    for yr in range(2020, 2027):
        fp = auc_dir / f"IPL_Auction_{yr}_Sold_Player.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        price_col = "Winning Bid in Rs" if "Winning Bid in Rs" in df.columns else "Price in rs"
        role_col = "Role" if "Role" in df.columns else None

        for _, row in df.iterrows():
            price_lakhs = parse_rupees_to_lakhs(row.get(price_col))
            if pd.isna(price_lakhs) or price_lakhs <= 0:
                continue
            records.append({
                "season": yr,
                "player_name": str(row["Name"]).strip(),
                "name_key": clean_name(row["Name"]),
                "init_key": surname_initial_key(row["Name"]),
                "raw_role": map_raw_role(row[role_col]) if role_col else np.nan,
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
    demand = pd.read_csv(project_dir / "skillset_demand_2027.csv")

    stats["sr"] = np.where(stats["balls_faced"] > 0, stats["runs"] * 100.0 / stats["balls_faced"], 0.0)
    stats["econ"] = np.where(stats["balls_bowled"] > 0, stats["runs_conceded"] * 6.0 / stats["balls_bowled"], 9.5)
    stats["rpm"] = stats["runs"] / stats["matches"].clip(lower=1)
    stats["wpm"] = stats["wickets"] / stats["matches"].clip(lower=1)
    stats["name_key"] = stats["player_name"].apply(clean_name)
    stats["init_key"] = stats["player_name"].apply(surname_initial_key)

    def infer_hist_role(r):
        if r["wickets"] >= 6 and r["runs"] >= 100:
            return "MID_AR"
        if r["balls_bowled"] >= 60:
            return "SPIN" if r["econ"] < 7.5 else "PACE"
        return "TOP_BAT"

    stats["inferred_role"] = stats.apply(infer_hist_role, axis=1)

    train_rows = []
    for yr in range(2020, 2027):
        prev = stats[stats["season"] == yr - 1].copy()
        if prev.empty:
            prev = stats[stats["season"] == yr].copy()
        prev_by_clean = prev.drop_duplicates("name_key").set_index("name_key")
        prev_by_init = prev.drop_duplicates("init_key").set_index("init_key")

        yr_sold = sold_df[sold_df["season"] == yr].copy()
        sold_ids = set()

        for _, srow in yr_sold.iterrows():
            st = None
            if srow["name_key"] in prev_by_clean.index:
                st = prev_by_clean.loc[srow["name_key"]]
            elif srow["init_key"] in prev_by_init.index:
                st = prev_by_init.loc[srow["init_key"]]

            if st is not None:
                sold_ids.add(st["player_id"])
                role = srow["raw_role"] if pd.notna(srow["raw_role"]) else st["inferred_role"]
                train_rows.append({
                    "season": yr,
                    "player_name": srow["player_name"],
                    "role_bucket": role,
                    "matches": st["matches"],
                    "rpm": st["rpm"],
                    "sr": st["sr"],
                    "wpm": st["wpm"],
                    "econ": st["econ"],
                    "runs": st["runs"],
                    "wickets": st["wickets"],
                    "is_mini_auction": srow["is_mini_auction"],
                    "sample_weight": srow["sample_weight"],
                    "sold": 1,
                    "price_lakhs": srow["price_lakhs"],
                })
            else:
                role = srow["raw_role"] if pd.notna(srow["raw_role"]) else "TOP_BAT"
                train_rows.append({
                    "season": yr,
                    "player_name": srow["player_name"],
                    "role_bucket": role,
                    "matches": 4,
                    "rpm": 14.0,
                    "sr": 128.0,
                    "wpm": 0.4,
                    "econ": 8.4,
                    "runs": 56,
                    "wickets": 2,
                    "is_mini_auction": srow["is_mini_auction"],
                    "sample_weight": srow["sample_weight"] * 0.85,
                    "sold": 1,
                    "price_lakhs": srow["price_lakhs"],
                })

        # Genuine UNSOLD pool: active in yr-1, not on yr roster, not in yr sold list
        yr_roster_ids = set(rosters[rosters["season"] == yr]["player_id"].dropna())
        unsold_candidates = prev[
            (~prev["player_id"].isin(sold_ids)) & (~prev["player_id"].isin(yr_roster_ids))
        ].copy()

        for _, urow in unsold_candidates.iterrows():
            train_rows.append({
                "season": yr,
                "player_name": urow["player_name"],
                "role_bucket": urow["inferred_role"],
                "matches": urow["matches"],
                "rpm": urow["rpm"],
                "sr": urow["sr"],
                "wpm": urow["wpm"],
                "econ": urow["econ"],
                "runs": urow["runs"],
                "wickets": urow["wickets"],
                "is_mini_auction": 1 if yr in MINI_AUCTION_YEARS else 0,
                "sample_weight": 1.0,
                "sold": 0,
                "price_lakhs": 0.0,
            })

    df_train = pd.DataFrame(train_rows).merge(demand, on="role_bucket", how="left")
    return df_train


def train_and_predict(project_dir):
    project_dir = Path(project_dir)
    df_train = build_training_frame(project_dir)

    feature_cols = [
        "matches",
        "rpm",
        "sr",
        "wpm",
        "econ",
        "runs",
        "wickets",
        "is_mini_auction",
        "role_demand_rank",
        "n_teams_needing_role",
        "n_big_purse_suitors",
    ]

    X = df_train[feature_cols].fillna(0.0)
    y_sold = df_train["sold"].values
    weights = df_train["sample_weight"].values

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X, y_sold, sample_weight=weights)

    sold_only = df_train[df_train["sold"] == 1].copy()
    X_reg = sold_only[feature_cols].fillna(0.0)
    y_log_price = np.log1p(sold_only["price_lakhs"].values)

    reg = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.04,
        max_depth=5,
        min_samples_leaf=8,
        random_state=42,
    )
    reg.fit(X_reg, y_log_price, sample_weight=sold_only["sample_weight"].values)

    # Prepare 2027 Candidate Pool (Released Pool + Top Unretained 2026 Multi-League Entrants)
    rel = pd.read_csv(project_dir / "released_2027_with_forecasts.csv")
    rel = rel[~rel["player_name_src"].isin(RETIRED_PLAYERS)].copy()
    ml = pd.read_csv(project_dir / "player_2026_multileague.csv")
    rosters = pd.read_csv(project_dir / "player_rosters.csv")
    demand = pd.read_csv(project_dir / "skillset_demand_2027.csv")

    ml_by_id = ml.set_index("player_id")
    ml_by_init = ml.drop_duplicates("player_name").copy()
    ml_by_init["init_key"] = ml_by_init["player_name"].apply(surname_initial_key)
    ml_by_init = ml_by_init.drop_duplicates("init_key").set_index("init_key")

    pool_rows = []
    seen_pids = set()

    # 1. Released pool (~81 active players -> ~40 expected sold)
    for _, r in rel.iterrows():
        pid = r["player_id"]
        ikey = surname_initial_key(r["player_name_src"])
        m = None
        if pd.notna(pid) and pid in ml_by_id.index:
            m = ml_by_id.loc[pid]
            seen_pids.add(pid)
        elif ikey in ml_by_init.index:
            m = ml_by_init.loc[ikey]
            seen_pids.add(m["player_id"])

        if m is not None:
            pool_rows.append({
                "pool_source": "RELEASED_2027",
                "prev_team": r["team"],
                "player_name": r["player_name_src"],
                "role_bucket": m["role_bucket"],
                "leagues_2026": m["leagues_played"],
                "matches": m["matches_2026"],
                "rpm": m["runs_per_match_2026"],
                "sr": m["sr_2026"],
                "wpm": m["wkts_per_match_2026"],
                "econ": m["econ_2026"],
                "runs": m["runs_2026"],
                "wickets": m["wickets_2026"],
            })
        else:
            pool_rows.append({
                "pool_source": "RELEASED_2027",
                "prev_team": r["team"],
                "player_name": r["player_name_src"],
                "role_bucket": "MID_AR",
                "leagues_2026": "none",
                "matches": 2,
                "rpm": r["last_runs_per_match"] if pd.notna(r["last_runs_per_match"]) else 8.0,
                "sr": r["sr"] if pd.notna(r["sr"]) else 120.0,
                "wpm": r["last_wickets_per_match"] if pd.notna(r["last_wickets_per_match"]) else 0.2,
                "econ": r["econ"] if pd.notna(r["econ"]) else 8.8,
                "runs": 16,
                "wickets": 1,
            })

    # 2. Fresh 2026 multi-league registrants (unretained active 2026 performers -> ~20 expected sold)
    retained_2026_ids = set(rosters[rosters["season"] == 2026]["player_id"].dropna()) - set(rel["player_id"].dropna())
    fresh = ml[
        (~ml["player_id"].isin(retained_2026_ids))
        & (~ml["player_id"].isin(seen_pids))
        & (ml["matches_2026"] >= 5)
    ].copy()
    fresh["impact"] = fresh["runs_per_match_2026"] * (fresh["sr_2026"] / 130.0) + fresh["wkts_per_match_2026"] * 22.0
    fresh = fresh.sort_values("impact", ascending=False).head(80)

    for _, m in fresh.iterrows():
        pool_rows.append({
            "pool_source": "FRESH_REGISTRANT",
            "prev_team": "Unattached",
            "player_name": m["player_name"],
            "role_bucket": m["role_bucket"],
            "leagues_2026": m["leagues_played"],
            "matches": m["matches_2026"],
            "rpm": m["runs_per_match_2026"],
            "sr": m["sr_2026"],
            "wpm": m["wkts_per_match_2026"],
            "econ": m["econ_2026"],
            "runs": m["runs_2026"],
            "wickets": m["wickets_2026"],
        })

    df_pool = pd.DataFrame(pool_rows).merge(demand, on="role_bucket", how="left")
    df_pool["is_mini_auction"] = 1

    X_pool = df_pool[feature_cols].fillna(0.0)
    df_pool["sold_prob"] = clf.predict_proba(X_pool)[:, 1]
    raw_lakhs = np.expm1(reg.predict(X_pool))
    df_pool["raw_price_cr"] = np.clip(raw_lakhs / 100.0, 0.30, 22.0)

    # Apply 40 (Released) + 20 (Fresh) = 60 total slots funnel constraint
    df_pool["status_pred"] = "UNSOLD"

    rel_idx = (
        df_pool[df_pool["pool_source"] == "RELEASED_2027"]
        .sort_values("sold_prob", ascending=False)
        .head(40)
        .index
    )
    fresh_idx = (
        df_pool[df_pool["pool_source"] == "FRESH_REGISTRANT"]
        .sort_values("sold_prob", ascending=False)
        .head(20)
        .index
    )

    df_pool.loc[rel_idx, "status_pred"] = "SOLD"
    df_pool.loc[fresh_idx, "status_pred"] = "SOLD"
    df_pool["predicted_price_cr"] = np.where(
        df_pool["status_pred"] == "SOLD",
        df_pool["raw_price_cr"].round(2),
        0.00,
    )

    df_pool = df_pool.sort_values(["status_pred", "predicted_price_cr", "sold_prob"], ascending=[True, False, False])
    out_csv = project_dir / "ipl_2027_auction_predictions_final.csv"
    df_pool.to_csv(out_csv, index=False)

    print(f"Training rows: {len(df_train)} (Sold: {y_sold.sum()}, Unsold: {(1 - y_sold).sum()})")
    print(f"2027 Auction Candidate Pool: {len(df_pool)} players")
    print(df_pool.groupby(["pool_source", "status_pred"]).size())
    print("\n=== Top 20 Predicted Buys (Dec 16, 2026 Mini-Auction) ===")
    cols = ["player_name", "pool_source", "role_bucket", "sold_prob", "status_pred", "predicted_price_cr"]
    print(df_pool[df_pool["status_pred"] == "SOLD"][cols].head(20).to_string(index=False))
    print("\n=== Sample Predicted UNSOLD Players ===")
    print(df_pool[df_pool["status_pred"] == "UNSOLD"][cols].head(10).to_string(index=False))


if __name__ == "__main__":
    train_and_predict(r"D:\DataScience_Classes\IPL_Auction_Project")

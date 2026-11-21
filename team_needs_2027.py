from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")

TEAM_PURSES = [
    {"team": "Lucknow Super Giants", "purse_cr": 47.45, "open_slots": 7, "open_os": 3},
    {"team": "Kolkata Knight Riders", "purse_cr": 41.65, "open_slots": 8, "open_os": 3},
    {"team": "Sunrisers Hyderabad", "purse_cr": 40.15, "open_slots": 7, "open_os": 3},
    {"team": "Delhi Capitals", "purse_cr": 39.50, "open_slots": 9, "open_os": 4},
    {"team": "Mumbai Indians", "purse_cr": 32.60, "open_slots": 9, "open_os": 2},
    {"team": "Chennai Super Kings", "purse_cr": 28.05, "open_slots": 6, "open_os": 2},
    {"team": "Rajasthan Royals", "purse_cr": 27.05, "open_slots": 6, "open_os": 3},
    {"team": "Punjab Kings", "purse_cr": 18.60, "open_slots": 6, "open_os": 2},
    {"team": "Royal Challengers Bengaluru", "purse_cr": 14.15, "open_slots": 5, "open_os": 1},
    {"team": "Gujarat Titans", "purse_cr": 8.75, "open_slots": 3, "open_os": 2},
]

ROLE_NEEDS = {
    "Lucknow Super Giants": {"PACE": 1, "MID_AR": 0, "SPIN": 1, "TOP_BAT": 0, "WK": 0},
    "Kolkata Knight Riders": {"PACE": 1, "MID_AR": 1, "SPIN": 0, "TOP_BAT": 1, "WK": 0},
    "Sunrisers Hyderabad": {"PACE": 0, "MID_AR": 1, "SPIN": 1, "TOP_BAT": 1, "WK": 1},
    "Delhi Capitals": {"PACE": 1, "MID_AR": 0, "SPIN": 0, "TOP_BAT": 1, "WK": 0},
    "Mumbai Indians": {"PACE": 1, "MID_AR": 0, "SPIN": 1, "TOP_BAT": 0, "WK": 1},
    "Chennai Super Kings": {"PACE": 1, "MID_AR": 0, "SPIN": 0, "TOP_BAT": 0, "WK": 0},
    "Rajasthan Royals": {"PACE": 0, "MID_AR": 1, "SPIN": 0, "TOP_BAT": 0, "WK": 0},
    "Punjab Kings": {"PACE": 1, "MID_AR": 1, "SPIN": 0, "TOP_BAT": 0, "WK": 0},
    "Royal Challengers Bengaluru": {"PACE": 0, "MID_AR": 0, "SPIN": 0, "TOP_BAT": 0, "WK": 1},
    "Gujarat Titans": {"PACE": 0, "MID_AR": 1, "SPIN": 0, "TOP_BAT": 0, "WK": 0},
}

ROLE_DEMAND_RANK = {
    "PACE": 1,
    "MID_AR": 2,
    "SPIN": 3,
    "TOP_BAT": 4,
    "WK": 5,
}


def build_team_needs_table():
    rows = []
    for info in TEAM_PURSES:
        t = info["team"]
        for role_bucket, needs_flag in ROLE_NEEDS[t].items():
            rows.append({
                "team": t,
                "purse_cr": info["purse_cr"],
                "open_slots": info["open_slots"],
                "open_os": info["open_os"],
                "role_bucket": role_bucket,
                "needs_role": needs_flag,
            })
    return pd.DataFrame(rows)


def summarize_skillset_demand(needs_df=None):
    if needs_df is None:
        needs_df = build_team_needs_table()

    records = []
    for role_bucket, grp in needs_df.groupby("role_bucket"):
        suitors = grp[grp["needs_role"] == 1]
        records.append({
            "role_bucket": role_bucket,
            "role_demand_rank": ROLE_DEMAND_RANK[role_bucket],
            "n_teams_needing_role": int(len(suitors)),
            "n_big_purse_suitors": int((suitors["purse_cr"] >= 25.0).sum()),
        })
    return pd.DataFrame(records).sort_values("role_demand_rank").reset_index(drop=True)


if __name__ == "__main__":
    needs = build_team_needs_table()
    needs.to_csv(PROJECT_DIR / "team_needs_2027.csv", index=False)
    demand = summarize_skillset_demand(needs)
    demand.to_csv(PROJECT_DIR / "skillset_demand_2027.csv", index=False)
    print(demand.to_string(index=False))

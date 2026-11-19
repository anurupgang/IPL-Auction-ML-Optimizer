import sys
from pathlib import Path

import pandas as pd

from auction_tools import build_crosswalk
from build_roster import clean_team_name

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")
RELEASED_FILE = "released_2027.csv"
CROSSWALK_SEASON = 2026


def main(project_dir=PROJECT_DIR):
    d = Path(project_dir)
    released = pd.read_csv(d / RELEASED_FILE)
    missing = {"team", "player_name"} - set(released.columns)
    assert not missing, f"{RELEASED_FILE} needs columns team, player_name (missing: {missing})"
    assert not released.duplicated(["team", "player_name"]).any(), "duplicate team/player rows in the released list"

    table = pd.DataFrame({
        "ipl_season": CROSSWALK_SEASON,
        "player_name_src": released["player_name"].astype(str).str.strip(),
        "team": released["team"].map(lambda t: clean_team_name(t)),
        "status": "released",
    })
    assert not table.duplicated(["ipl_season", "player_name_src"]).any(), \
        "the same player name appears twice; resolve it before matching"

    roster = pd.read_csv(d / "player_rosters.csv")
    cw = build_crosswalk(table, roster, review_path=d / "released_crosswalk_review.csv")

    fc = pd.read_csv(d / "performance_forecast_2027.csv")
    out = cw.merge(fc.drop(columns=["player_name"]), on="player_id", how="left", validate="m:1")
    assert len(out) == len(table)
    out.to_csv(d / "released_2027_with_forecasts.csv", index=False)

    matched = out["player_id"].notna().sum()
    with_fc = out["forecast_runs_per_match"].notna().sum()
    with_wk = out["forecast_wickets_per_match"].notna().sum()
    print(f"\nreleased players: {len(out)} | matched to a player_id: {matched} | "
          f"with a runs forecast: {with_fc} | with a wickets forecast: {with_wk}")
    print("Players with NO player_id (check each: new to the IPL, spelling, or a retired player):")
    print(out[out["player_id"].isna()][["team", "player_name_src", "match_method"]].to_string(index=False))
    print(f"\nSaved {d / 'released_2027_with_forecasts.csv'}")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir() else PROJECT_DIR)

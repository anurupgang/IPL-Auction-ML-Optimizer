import json
import re
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")
DATA_DIR_NAME = "data"
ROSTER_NAME = "player_rosters.csv"
OUTPUT_NAME = "player_features.csv"
EVENT_FILTER = "indian premier league"

def get_ipl_season(info):
    return int(info["dates"][0][:4])

def extract_match_stats(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    info = data["info"]

    event = info.get("event")
    event_name = event.get("name") if isinstance(event, dict) else event
    if EVENT_FILTER and event_name and EVENT_FILTER not in str(event_name).lower():
        return None

    season = get_ipl_season(info)
    registry = info.get("registry", {}).get("people", {})
    
    player_match_stats = {}

    for innings in data.get("innings", []):
        batting_team = innings.get("team")
        for over in innings.get("overs", []):
            for ball in over.get("deliveries", []):
                batter = ball["batter"]
                bowler = ball["bowler"]
                runs_dict = ball.get("runs", {})
                batter_runs = runs_dict.get("batter", 0)
                extras = runs_dict.get("extras", 0)
                is_wide = "extras" in ball and "wides" in ball["extras"]
                is_noball = "extras" in ball and "noballs" in ball["extras"]
                
                # Batter stats
                b_id = registry.get(batter)
                if b_id:
                    stats = player_match_stats.setdefault(b_id, {"player_name": batter, "runs": 0, "balls": 0, "fours": 0, "sixes": 0, "wickets": 0, "balls_bowled": 0, "runs_conceded": 0})
                    stats["runs"] += batter_runs
                    if not is_wide:
                        stats["balls"] += 1
                    if batter_runs == 4:
                        stats["fours"] += 1
                    elif batter_runs == 6:
                        stats["sixes"] += 1

                # Bowler stats
                bw_id = registry.get(bowler)
                if bw_id and not is_wide and not is_noball:
                    bw_stats = player_match_stats.setdefault(bowler, {"player_name": bowler, "runs": 0, "balls": 0, "fours": 0, "sixes": 0, "wickets": 0, "balls_bowled": 0, "runs_conceded": 0})
                    bw_stats["balls_bowled"] += 1
                    bw_stats["runs_conceded"] += (batter_runs + extras)
                    
                    # Check wickets
                    if "wickets" in ball:
                        for w in ball["wickets"]:
                            if w.get("kind") not in ["run out", "obstructing the field", "retired hurt"]:
                                bw_stats["wickets"] += 1

    rows = []
    for p_id, stats in player_match_stats.items():
        rows.append({
            "player_id": p_id,
            "player_name": stats["player_name"],
            "season": season,
            "match_runs": stats["runs"],
            "match_balls": stats["balls"],
            "match_fours": stats["fours"],
            "match_sixes": stats["sixes"],
            "match_wickets": stats["wickets"],
            "match_balls_bowled": stats["balls_bowled"],
            "match_runs_conceded": stats["runs_conceded"]
        })
    return rows

def main():
    project_dir = PROJECT_DIR
    data_dir = project_dir / DATA_DIR_NAME
    files = sorted(data_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files found in {data_dir}")

    all_match_rows = []
    for path in files:
        res = extract_match_stats(path)
        if res:
            all_match_rows.extend(res)

    if not all_match_rows:
        raise ValueError("No match stats extracted.")

    df_match = pd.DataFrame(all_match_rows)
    
    season_stats = df_match.groupby(["player_id", "season"], as_index=False).agg({
        "player_name": "last",
        "match_runs": "sum",
        "match_balls": "sum",
        "match_fours": "sum",
        "match_sixes": "sum",
        "match_wickets": "sum",
        "match_balls_bowled": "sum",
        "match_runs_conceded": "sum"
    })

    roster_path = project_dir / ROSTER_NAME
    if not roster_path.exists():
        raise FileNotFoundError(f"Roster file not found at {roster_path}. Run build_roster.py first.")
    
    df_roster = pd.read_csv(roster_path)

    df_merged = pd.merge(df_roster, season_stats, on=["player_id", "season"], how="left").fillna({
        "match_runs": 0, "match_balls": 0, "match_fours": 0, "match_sixes": 0,
        "match_wickets": 0, "match_balls_bowled": 0, "match_runs_conceded": 0
    })

    df_merged = df_merged.sort_values(["player_id", "season"]).reset_index(drop=True)

    df_merged["prior_matches"] = df_merged.groupby("player_id")["matches"].cumsum() - df_merged["matches"]
    df_merged["prior_runs"] = df_merged.groupby("player_id")["match_runs"].cumsum() - df_merged["match_runs"]
    df_merged["prior_balls"] = df_merged.groupby("player_id")["match_balls"].cumsum() - df_merged["match_balls"]
    df_merged["prior_wickets"] = df_merged.groupby("player_id")["match_wickets"].cumsum() - df_merged["match_wickets"]
    df_merged["prior_balls_bowled"] = df_merged.groupby("player_id")["match_balls_bowled"].cumsum() - df_merged["match_balls_bowled"]
    df_merged["prior_runs_conceded"] = df_merged.groupby("player_id")["match_runs_conceded"].cumsum() - df_merged["match_runs_conceded"]

    df_merged["prior_batting_sr"] = (df_merged["prior_runs"] / df_merged["prior_balls"] * 100).fillna(0)
    df_merged["prior_bowling_econ"] = (df_merged["prior_runs_conceded"] / (df_merged["prior_balls_bowled"] / 6)).fillna(0)

    out_path = project_dir / OUTPUT_NAME
    df_merged.to_csv(out_path, index=False)
    print(f"Feature dataset built successfully! Shape: {df_merged.shape} | Saved to: {out_path}")

if __name__ == "__main__":
    main()
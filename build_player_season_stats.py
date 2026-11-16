import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")
DATA_DIR = PROJECT_DIR / "data"
OUT_FILE = PROJECT_DIR / "player_season_stats.csv"

def build_stats():
    json_files = list(DATA_DIR.glob("*.json"))
    print(f"Processing {len(json_files)} Cricsheet match files...")
    
    match_rows = []
    
    for f in json_files:
        with open(f, "r", encoding="utf-8") as file:
            data = json.load(file)
            
        info = data.get("info", {})
        dates = info.get("dates", [])
        if not dates:
            continue
        season = int(dates[0][:4]) # Calendar year from match date
        
        registry = info.get("registry", {}).get("people", {})
        
        match_players = set()
        match_batter_stats = {}
        match_bowler_stats = {}
        
        def get_id(name):
            return registry.get(name, name)

        for inn in data.get("innings", []):
            for over in inn.get("overs", []):
                for delivery in over.get("deliveries", []):
                    batter = delivery.get("batter")
                    bowler = delivery.get("bowler")
                    
                    b_id = get_id(batter)
                    bowl_id = get_id(bowler)
                    
                    match_players.add(b_id)
                    match_players.add(bowl_id)
                    
                    # Batting stats
                    if b_id not in match_batter_stats:
                        match_batter_stats[b_id] = [0, 0]
                    runs_batter = delivery.get("runs", {}).get("batter", 0)
                    is_legal_ball = "extras" not in delivery or "wides" not in delivery.get("extras", {})
                    match_batter_stats[b_id][0] += runs_batter
                    if is_legal_ball:
                        match_batter_stats[b_id][1] += 1
                        
                    # Bowling stats
                    if bowl_id not in match_bowler_stats:
                        match_bowler_stats[bowl_id] = [0, 0, 0]
                    
                    extras = delivery.get("extras", {})
                    is_wide = "wides" in extras
                    is_noball = "noballs" in extras
                    if not is_wide and not is_noball:
                        match_bowler_stats[bowl_id][0] += 1
                        
                    runs_total = delivery.get("runs", {}).get("total", 0)
                    match_bowler_stats[bowl_id][1] += runs_total
                    
                    wickets = delivery.get("wickets", [])
                    if wickets:
                        for w in wickets:
                            kind = w.get("kind", "")
                            if kind not in ["run out", "retired out", "obstructing the field"]:
                                match_bowler_stats[bowl_id][2] += 1

        all_match_pids = match_players.union(match_batter_stats.keys()).union(match_bowler_stats.keys())
        for pid in all_match_pids:
            b_stats = match_batter_stats.get(pid, [0, 0])
            bowl_stats = match_bowler_stats.get(pid, [0, 0, 0])
            match_rows.append({
                "player_id": pid,
                "season": season,
                "matches": 1,
                "runs": b_stats[0],
                "balls_faced": b_stats[1],
                "balls_bowled": bowl_stats[0],
                "runs_conceded": bowl_stats[1],
                "wickets": bowl_stats[2]
            })
            
    df_matches = pd.DataFrame(match_rows)
    if df_matches.empty:
        print("Error: No match rows extracted!")
        return

    stats = df_matches.groupby(["player_id", "season"], as_index=False).sum()
    stats["player_name"] = stats["player_id"]
    
    stats.to_csv(OUT_FILE, index=False)
    print(f"Successfully built player season stats! Shape: {stats.shape}")

if __name__ == "__main__":
    build_stats()

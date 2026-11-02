import json
import re
import sys
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")
DATA_DIR_NAME = "data"
OUTPUT_NAME = "player_rosters.csv"
EVENT_FILTER = "indian premier league"

TEAM_ALIASES = {
    "Chennai Super Kings": ["CSK"],
    "Deccan Chargers": ["DCH"],
    "Delhi Capitals": ["Delhi Daredevils", "DD"],
    "Gujarat Lions": ["GL"],
    "Gujarat Titans": ["GT"],
    "Kochi Tuskers Kerala": ["Kochi Tuskers", "KTK"],
    "Kolkata Knight Riders": ["KKR"],
    "Lucknow Super Giants": ["LSG"],
    "Mumbai Indians": ["MI"],
    "Pune Warriors": ["Pune Warriors India", "PWI"],
    "Punjab Kings": ["Kings XI Punjab", "Kings Eleven Punjab", "Kings 11 Punjab", "KXIP", "PBKS"],
    "Rajasthan Royals": ["RR"],
    "Rising Pune Supergiant": ["Rising Pune Supergiants", "Pune Supergiant", "Pune Supergiants", "RPS"],
    "Royal Challengers Bengaluru": ["Royal Challengers Bangalore", "RCB"],
    "Sunrisers Hyderabad": ["SRH"],
}

def _normalise(text):
    text = str(text).lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()

_TEAM_LOOKUP = {}
for _canonical, _aliases in TEAM_ALIASES.items():
    for _variant in [_canonical] + _aliases:
        _TEAM_LOOKUP[_normalise(_variant)] = _canonical

def standardize_team(name, season=None):
    key = _normalise(name)
    if key == "dc":
        return "Deccan Chargers" if (season is not None and season <= 2012) else "Delhi Capitals"
    if key in _TEAM_LOOKUP:
        return _TEAM_LOOKUP[key]
    return str(name).strip()

def get_ipl_season(info):
    return int(info["dates"][0][:4])

def parse_match(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    info = data["info"]

    event = info.get("event")
    event_name = event.get("name") if isinstance(event, dict) else event
    if EVENT_FILTER and event_name and EVENT_FILTER not in str(event_name).lower():
        return None

    season = get_ipl_season(info)
    registry = info.get("registry", {}).get("people", {})
    teams = info.get("teams", [])

    squad = {team: set(names) for team, names in info.get("players", {}).items()}

    for innings in data.get("innings", []):
        batting_team = innings.get("team")
        bowling_teams = [t for t in teams if t != batting_team]
        for over in innings.get("overs", []):
            for ball in over.get("deliveries", []):
                squad.setdefault(batting_team, set()).update([ball["batter"], ball["non_striker"]])
                if len(bowling_teams) == 1:
                    squad.setdefault(bowling_teams[0], set()).add(ball["bowler"])

    match_id = Path(path).stem
    rows, n_missing = [], 0
    for raw_team, names in squad.items():
        team = standardize_team(raw_team, season)
        for name in names:
            player_id = registry.get(name)
            if player_id is None:
                n_missing += 1
                continue
            rows.append({
                "player_id": player_id,
                "player_name": name,
                "season": season,
                "team": team,
                "match_id": match_id,
            })
    return rows, n_missing

def main():
    project_dir = PROJECT_DIR
    data_dir = project_dir / DATA_DIR_NAME
    files = sorted(data_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files found in {data_dir}")

    all_rows, skipped, failed = [], 0, []
    for path in files:
        try:
            result = parse_match(path)
        except Exception as err:
            failed.append((path.name, repr(err)))
            continue
        if result is None:
            skipped += 1
            continue
        rows, _ = result
        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("No roster rows were built. Check EVENT_FILTER and data folder.")

    df = pd.DataFrame(all_rows)

    roster = (
        df.groupby(["player_id", "season", "team"], as_index=False)
          .agg(player_name=("player_name", lambda s: s.mode().iat[0]),
               matches=("match_id", "nunique"))
          .sort_values(["season", "team", "player_name"])
          .reset_index(drop=True)
    )[["player_id", "player_name", "season", "team", "matches"]]

    out_path = project_dir / OUTPUT_NAME
    roster.to_csv(out_path, index=False)

    print(f"Files read: {len(files)} | skipped: {skipped} | failed: {len(failed)}")
    print(f"Roster rows built: {len(roster)} | Saved to: {out_path}")

if __name__ == "__main__":
    main()
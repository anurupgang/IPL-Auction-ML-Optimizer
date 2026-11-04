import pandas as pd
from pathlib import Path

roster = pd.read_csv("player_rosters.csv")

def roster_features_as_of(roster, season):
    """Features for every player with IPL history strictly BEFORE season."""
    hist = roster[roster["season"] < season]
    per_season = hist.groupby(["player_id", "season"], as_index=False)["matches"].sum()

    out = per_season.groupby("player_id").agg(
        prior_matches=("matches", "sum"),
        prior_seasons=("season", "nunique"),
        last_season_played=("season", "max"),
    ).reset_index()
    out["seasons_since_last"] = season - out["last_season_played"]

    prev = (per_season[per_season["season"] == season - 1][["player_id", "matches"]]
            .rename(columns={"matches": "last_season_matches"}))
    out = out.merge(prev, on="player_id", how="left")
    out["last_season_matches"] = out["last_season_matches"].fillna(0)

    latest = hist.merge(out[["player_id", "last_season_played"]], on="player_id")
    latest = latest[latest["season"] == latest["last_season_played"]]
    prev_team = (latest.sort_values("matches").groupby("player_id").tail(1)[["player_id", "team"]]
                 .rename(columns={"team": "prev_team"}))
    out = out.merge(prev_team, on="player_id", how="left")

    out["ipl_season"] = season
    out["has_ipl_history"] = 1
    return out

features = pd.concat([roster_features_as_of(roster, s) for s in range(2009, 2028)],
                     ignore_index=True)
assert not features.duplicated(["player_id", "ipl_season"]).any()
features.to_csv("player_features.csv", index=False)
print(f"Corrected player_features.csv generated successfully! Shape: {features.shape}")

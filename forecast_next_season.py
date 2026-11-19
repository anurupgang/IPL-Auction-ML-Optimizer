"""
forecast_next_season.py   (the Cricsheet fallback project)

Question: using only what is known BEFORE a season, how well can we forecast a player's runs per match
and wickets per match in that season?  The target is real (it comes from Cricsheet), so there is no
circularity and no auction data is needed.

Input : player_season_stats.csv from build_player_season_stats.py
        (one row per player_id, season; needs player_id, season, matches, runs, balls_faced,
         wickets, balls_bowled, runs_conceded)
Output: a validation table (printed) and performance_forecast_2027.csv

Run from Anaconda Prompt:
    python forecast_next_season.py                       # forecast IPL 2027 from data through 2026
    python forecast_next_season.py D:\\some\\folder 2026   # forecast IPL 2026 using ONLY data through 2025
The second form is how you check forecasts against what really happened (for example, 2026 auction prices).

Leakage rules: every feature for season S is built from seasons strictly before S, validation always trains on
seasons before the test season, and the final model is only used on 2027 rows (features through IPL 2026).
Limitation: the target exists only for players who actually played >= MIN_MATCHES in that season, so this is a
forecast of performance IF the player plays, not of selection or injury.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

PROJECT_DIR = Path(r"D:\DataScience_Classes\IPL_Auction_Project")
STATS_FILE = "player_season_stats.csv"
OUT_FILE = "performance_forecast_2027.csv"
FORECAST_SEASON = 2027
MIN_MATCHES = 5            # a target season must have at least this many matches
MIN_PRIOR_BALLS = 60       # "a batter" / "a bowler" = at least this many balls faced / bowled before the season
N_TEST_SEASONS = 4         # validate on the last four completed seasons
COUNT_COLS = ["matches", "runs", "balls_faced", "wickets", "balls_bowled", "runs_conceded"]


def safe_div(a, b):
    """a / b, NaN where b is 0 (an undefined rate is NaN, never 0)."""
    b = np.asarray(b, dtype=float)
    return np.where(b > 0, np.asarray(a, dtype=float) / np.where(b > 0, b, 1.0), np.nan)


def build_table(stats, forecast_season):
    """One row per (player_id, season) with features from earlier seasons, plus placeholder rows for forecast_season."""
    need = {"player_id", "season"} | set(COUNT_COLS)
    missing = need - set(stats.columns)
    assert not missing, f"stats table is missing columns: {missing}"
    stats = stats.copy()
    stats["player_id"] = stats["player_id"].astype(str)
    assert not stats.duplicated(["player_id", "season"]).any(), "need ONE row per (player_id, season)"
    if "player_name" not in stats.columns:
        stats["player_name"] = stats["player_id"]
    stats["is_future"] = False

    # placeholder rows for the season to forecast: every player seen in the last 3 seasons
    last_seen = stats.groupby("player_id")["season"].max()
    recent = last_seen[last_seen >= forecast_season - 3].index
    names = stats.sort_values("season").groupby("player_id")["player_name"].last()
    future = pd.DataFrame({"player_id": recent, "season": forecast_season})
    future["player_name"] = future["player_id"].map(names)
    for c in COUNT_COLS:
        future[c] = 0
    future["is_future"] = True
    df = pd.concat([stats[["player_id", "season", "player_name", "is_future"] + COUNT_COLS], future], ignore_index=True)
    df = df.sort_values(["player_id", "season"]).reset_index(drop=True)

    g = df.groupby("player_id")
    for c in COUNT_COLS:                                  # exclusive running total = everything BEFORE this season
        df[f"prior_{c}"] = g[c].cumsum() - df[c]
    df["prior_seasons"] = g.cumcount()
    df["seasons_since_last"] = df["season"] - g["season"].shift(1)

    for k in (1, 2, 3):                                   # relative lags: last1 = the season right before
        lag = df[["player_id", "season"] + COUNT_COLS].copy()
        lag["season"] = lag["season"] + k
        lag = lag.rename(columns={c: f"{c}_last{k}" for c in COUNT_COLS})
        df = df.merge(lag, on=["player_id", "season"], how="left", validate="1:1")
        lag_cols = [f"{c}_last{k}" for c in COUNT_COLS]
        df[lag_cols] = df[lag_cols].fillna(0)             # counts: not playing that season = 0

    df["prior_sr"] = safe_div(df["prior_runs"] * 100, df["prior_balls_faced"])
    df["prior_econ"] = safe_div(df["prior_runs_conceded"] * 6, df["prior_balls_bowled"])
    df["prior_rpm"] = safe_div(df["prior_runs"], df["prior_matches"])
    df["prior_wpm"] = safe_div(df["prior_wickets"], df["prior_matches"])
    df["rpm_last1"] = safe_div(df["runs_last1"], df["matches_last1"])
    df["wpm_last1"] = safe_div(df["wickets_last1"], df["matches_last1"])
    df["sr_last1"] = safe_div(df["runs_last1"] * 100, df["balls_faced_last1"])
    df["econ_last1"] = safe_div(df["runs_conceded_last1"] * 6, df["balls_bowled_last1"])

    # targets (real outcomes in the season itself; NaN for the placeholder rows)
    df["y_rpm"] = np.where(df["is_future"], np.nan, safe_div(df["runs"], df["matches"]))
    df["y_wpm"] = np.where(df["is_future"], np.nan, safe_div(df["wickets"], df["matches"]))
    df["has_history"] = df["prior_seasons"] >= 1
    return df


FEATS = (
    [f"prior_{c}" for c in COUNT_COLS]
    + ["prior_seasons", "seasons_since_last", "prior_sr", "prior_econ", "prior_rpm", "prior_wpm"]
    + [f"{c}_last{k}" for k in (1, 2, 3) for c in COUNT_COLS]
    + ["rpm_last1", "wpm_last1", "sr_last1", "econ_last1"]
)

TARGETS = {   # name -> (target column, eligibility column, last-season baseline, career baseline)
    "runs per match": ("y_rpm", "is_batter", "rpm_last1", "prior_rpm"),
    "wickets per match": ("y_wpm", "is_bowler", "wpm_last1", "prior_wpm"),
}


def make_model():
    return HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=15, learning_rate=0.05,
                                         max_iter=200, l2_regularization=1.0, random_state=0)


def rho(a, b):
    return spearmanr(a, b, nan_policy="omit")[0]


def evaluate(df, label, target, elig, last_col, career_col, test_seasons):
    d = df[(~df["is_future"]) & df["has_history"] & df[elig] & (df["matches"] >= MIN_MATCHES) & df[target].notna()]
    rows = []
    for y in test_seasons:
        tr, te = d[d["season"] < y], d[d["season"] == y]
        if len(tr) < 100 or len(te) < 10:
            continue
        league = tr[target].mean()
        pred = make_model().fit(tr[FEATS], tr[target]).predict(te[FEATS])
        last = te[last_col].fillna(te[career_col]).fillna(league)
        career = te[career_col].fillna(league)
        rows.append({"test_season": y, "n_test": len(te),
                     "model_MAE": mean_absolute_error(te[target], pred),
                     "last_season_MAE": mean_absolute_error(te[target], last),
                     "career_MAE": mean_absolute_error(te[target], career),
                     "league_MAE": mean_absolute_error(te[target], np.full(len(te), league)),
                     "model_rho": rho(te[target], pred), "last_season_rho": rho(te[target], last)})
    res = pd.DataFrame(rows)
    print(f"\n=== {label}: trained on seasons BEFORE each test season ===")
    if res.empty:
        print("not enough rows to validate")
    else:
        print(res.round(3).to_string(index=False))
        print(f"mean MAE  model {res.model_MAE.mean():.3f} | last season {res.last_season_MAE.mean():.3f} | "
              f"career {res.career_MAE.mean():.3f} | league mean {res.league_MAE.mean():.3f}")
    return d


def leakage_check(df, n=50):
    """Independent recomputation: prior_runs must equal the sum of that player's runs in EARLIER seasons."""
    real = df[~df["is_future"]]
    sample = real.sample(min(n, len(real)), random_state=0)
    bad = 0
    for r in sample.itertuples():
        expected = real[(real["player_id"] == r.player_id) & (real["season"] < r.season)]["runs"].sum()
        bad += abs(expected - r.prior_runs) > 1e-9
    print(f"leakage check: {bad} of {len(sample)} sampled rows have prior_runs != sum of earlier seasons (0 expected)")
    assert bad == 0


def main(project_dir=PROJECT_DIR, forecast_season=FORECAST_SEASON):
    project_dir = Path(project_dir)
    forecast_season = int(forecast_season)
    stats = pd.read_csv(project_dir / STATS_FILE)
    stats = stats[stats["season"] < forecast_season]          # nothing from the forecast season or later is used
    assert stats["season"].max() < forecast_season
    print(f"stats table: {stats.shape}, seasons {stats['season'].min()}-{stats['season'].max()}, "
          f"players {stats['player_id'].nunique()} | forecasting IPL {forecast_season}")
    df = build_table(stats, forecast_season)
    leakage_check(df)
    df["is_batter"] = df["prior_balls_faced"] >= MIN_PRIOR_BALLS
    df["is_bowler"] = df["prior_balls_bowled"] >= MIN_PRIOR_BALLS

    last_done = int(stats["season"].max())
    test_seasons = list(range(last_done - N_TEST_SEASONS + 1, last_done + 1))
    out = df[df["is_future"] & df["has_history"]][["player_id", "player_name", "seasons_since_last"]].copy()
    
    for label, (target, elig, last_col, career_col) in TARGETS.items():
        train = evaluate(df, label, target, elig, last_col, career_col, test_seasons)
        model = make_model().fit(train[FEATS], train[target])
        fut = df[df["is_future"] & df["has_history"] & df[elig]]
        name = label.replace(" ", "_")
        out.loc[fut.index, "forecast_" + name] = pd.Series(model.predict(fut[FEATS]), index=fut.index)   # by label
        out.loc[fut.index, "last_" + name] = fut[last_col]
        
    # Inject efficiency metrics (Strike Rate and Economy) into output table
    fut_all = df[df["is_future"] & df["has_history"]]
    out["sr"] = fut_all["sr_last1"].fillna(fut_all["prior_sr"])
    out["econ"] = fut_all["econ_last1"].fillna(fut_all["prior_econ"])

    out = out.sort_values("forecast_runs_per_match", ascending=False)
    out_path = project_dir / f"performance_forecast_{forecast_season}.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {len(out)} forecasts for IPL {forecast_season} to {out_path}")
    print("Top 5 by forecast runs per match:")
    print(out.head(5).round(2).to_string(index=False))
    return df, out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    folder = args[0] if args and Path(args[0]).is_dir() else PROJECT_DIR
    season = next((a for a in args if a.isdigit()), FORECAST_SEASON)
    main(folder, season)
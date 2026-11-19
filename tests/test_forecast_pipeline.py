"""
tests/test_forecast_pipeline.py

Run from the project folder (the one that holds forecast_next_season.py):
    python -m pytest tests -v

The first group of tests builds a small synthetic league inside the test, so it runs anywhere.
The "real data" tests at the bottom run on player_season_stats.csv and are skipped if it is not there.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forecast_next_season as fns   # noqa: E402


def make_stats(n_players=200, first=2009, last=2026, seed=0):
    """Synthetic Cricsheet-style player_season_stats: one row per (player_id, season)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_players):
        pid = f"{i:08x}"
        debut = int(rng.integers(first, last - 2))
        skill = rng.uniform(8, 38)
        for s in range(debut, min(last, debut + int(rng.integers(3, 12))) + 1):
            if rng.random() < 0.15:
                continue                                     # skipped season
            m = int(rng.integers(3, 17))
            runs = int(rng.poisson(max(2, skill + rng.normal(0, 2)) * m))
            bf = int(runs / rng.uniform(0.9, 1.5)) + m
            wk = int(rng.poisson(0.6 * m)) if i % 3 == 0 else 0
            bb = (wk * 20 + m * 10) if i % 3 == 0 else 0
            rows.append((pid, f"Player {i}", s, m, runs, bf, wk, bb, int(bb / 6 * 8.5)))
    return pd.DataFrame(rows, columns=["player_id", "player_name", "season", "matches", "runs",
                                       "balls_faced", "wickets", "balls_bowled", "runs_conceded"])


@pytest.fixture(scope="module")
def stats():
    return make_stats()


def test_duplicate_player_seasons_are_rejected(stats):
    dup = pd.concat([stats, stats.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError):
        fns.build_table(dup, 2027)


def test_one_row_per_player_season_in_built_table(stats):
    df = fns.build_table(stats, 2027)
    assert not df.duplicated(["player_id", "season"]).any()


def test_prior_runs_equals_sum_of_earlier_seasons(stats):
    df = fns.build_table(stats, 2027)
    real = df[~df["is_future"]]
    earlier = real.merge(real[["player_id", "season", "runs"]], on="player_id", suffixes=("", "_earlier"))
    expected = (earlier[earlier["season_earlier"] < earlier["season"]]
                .groupby(["player_id", "season"])["runs_earlier"].sum())
    check = real.set_index(["player_id", "season"])["prior_runs"]
    expected = expected.reindex(check.index).fillna(0)
    assert np.allclose(check.values, expected.values)


def test_features_do_not_depend_on_the_future(stats):
    """Features for a season must be identical whether or not later seasons exist in the stats table."""
    through_2023 = fns.build_table(stats[stats["season"] <= 2023], 2024)
    full = fns.build_table(stats, 2027)
    a = through_2023[~through_2023["is_future"]].set_index(["player_id", "season"])[fns.FEATS]
    b = full[(~full["is_future"]) & (full["season"] <= 2023)].set_index(["player_id", "season"])[fns.FEATS]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_dtype=False)


def test_lags_are_relative_and_zero_when_not_played():
    s = pd.DataFrame({"player_id": ["a"] * 3, "player_name": ["A"] * 3, "season": [2020, 2022, 2023],
                      "matches": [10, 12, 14], "runs": [100, 300, 400], "balls_faced": [80, 200, 260],
                      "wickets": [0, 0, 0], "balls_bowled": [0, 0, 0], "runs_conceded": [0, 0, 0]})
    df = fns.build_table(s, 2024).set_index(["player_id", "season"])
    row = df.loc[("a", 2024)]                 # placeholder row for the forecast season
    assert (row["runs_last1"], row["runs_last2"], row["runs_last3"]) == (400, 300, 0)   # 2021 was skipped -> 0
    assert row["prior_runs"] == 800 and row["prior_seasons"] == 3 and row["seasons_since_last"] == 1


def test_undefined_rates_are_nan_not_zero():
    s = pd.DataFrame({"player_id": ["a", "a"], "player_name": ["A", "A"], "season": [2020, 2021],
                      "matches": [8, 9], "runs": [0, 0], "balls_faced": [0, 0],
                      "wickets": [5, 6], "balls_bowled": [96, 100], "runs_conceded": [120, 130]})
    df = fns.build_table(s, 2022).set_index(["player_id", "season"])
    row = df.loc[("a", 2022)]
    assert np.isnan(row["prior_sr"]) and np.isnan(row["sr_last1"])          # never faced a ball
    assert row["prior_econ"] == pytest.approx((250 * 6) / 196)


def test_forecast_rows_have_no_target_and_debutants_have_no_history(stats):
    df = fns.build_table(stats, 2027)
    fut = df[df["is_future"]]
    assert fut["y_rpm"].isna().all() and fut["y_wpm"].isna().all()
    first_rows = df[(~df["is_future"])].groupby("player_id").head(1)
    assert (~first_rows["has_history"]).all()                               # a player's first season has no history


def test_rates_use_matches_as_the_denominator(stats):
    df = fns.build_table(stats, 2027)
    real = df[(~df["is_future"]) & (df["matches"] > 0)]
    assert np.allclose(real["y_rpm"], real["runs"] / real["matches"])
    assert real["y_rpm"].max() < 100          # a per-match rate; season totals would be in the hundreds


def test_as_of_run_never_uses_the_forecast_season(stats, tmp_path):
    stats.to_csv(tmp_path / fns.STATS_FILE, index=False)
    fns.main(tmp_path, 2025)
    out = pd.read_csv(tmp_path / "performance_forecast_2025.csv")
    debut_2025 = set(stats[stats["season"] == 2025]["player_id"]) - set(stats[stats["season"] < 2025]["player_id"])
    assert not (set(out["player_id"]) & debut_2025), "a 2025 debutant appears in the as-of-2025 forecast"


# ------------------------- real data (skipped when the file is not there) -------------------------
REAL = ROOT / fns.STATS_FILE


@pytest.mark.skipif(not REAL.exists(), reason="player_season_stats.csv not found")
def test_real_ids_are_registry_ids_and_seasons_are_calendar_years():
    real = pd.read_csv(REAL)
    assert real["player_id"].astype(str).map(lambda x: bool(re.fullmatch(r"[0-9a-f]{8}", x))).all()
    assert real["season"].min() == 2008 and real["season"].max() <= 2026


@pytest.mark.skipif(not REAL.exists(), reason="player_season_stats.csv not found")
def test_real_stats_are_plausible_per_season_numbers():
    real = pd.read_csv(REAL)
    assert not real.duplicated(["player_id", "season"]).any()
    assert real["matches"].between(1, 20).all()
    assert (real["runs"] / real["matches"].clip(lower=1)).max() < 100
    kohli_2016 = real[(real["season"] == 2016) & (real["runs"] == 973)]
    assert len(kohli_2016) == 1 and kohli_2016.iloc[0]["balls_faced"] == 640
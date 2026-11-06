"""
auction_tools.py
Turn raw auction CSVs into ONE clean table and attach Cricsheet player_ids.
"""
import re
import unicodedata
from difflib import SequenceMatcher
import numpy as np
import pandas as pd

try:
    from build_roster import standardize_team
except ImportError as err:
    raise ImportError("auction_tools.py needs build_roster.py in the same folder.") from err

STANDARD_COLS = ["ipl_season", "auction_type", "player_name_src", "team", "status",
                 "base_price_lakhs", "price_lakhs", "role", "is_overseas", "is_capped"]
UNIT_TO_LAKHS = {"lakhs": 1.0, "crore": 100.0, "rupees": 1e-5}
RECENT = 3
ACCEPTED = {"unique", "team_confirmed", "activity", "token_match", "fuzzy_auto", "manual"}

def parse_price_to_lakhs(value, default_unit="lakhs"):
    if pd.isna(value): return np.nan
    if isinstance(value, (int, float, np.number)): return float(value) * UNIT_TO_LAKHS[default_unit]
    s = str(value).lower().replace(",", "")
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m: return np.nan
    num, rest = float(m.group()), s[m.end():].strip()
    if rest.startswith("cr"): return num * 100
    if rest.startswith("l"): return num
    return num * UNIT_TO_LAKHS[default_unit]

def _norm_status(x):
    s = str(x).strip().lower()
    if "unsold" in s: return "unsold"
    if "sold" in s or "rtm" in s: return "sold"
    return np.nan

def _norm_role(x):
    s = str(x).strip().lower()
    if "keeper" in s or re.search(r"\bwk\b", s): return "WK"
    if "all" in s or s == "ar": return "AR"
    if "bowl" in s: return "BOWL"
    if "bat" in s: return "BAT"
    return np.nan

def _to_flag(x, true_sub, false_sub):
    s = str(x).strip().lower()
    if s in ("false", "no", "0", "0.0", "n") or any(w in s for w in false_sub): return 0.0
    if s in ("true", "yes", "1", "1.0", "y") or any(w in s for w in true_sub): return 1.0
    return np.nan

def load_auction_file(source, ipl_season, auction_type, colmap, price_unit="lakhs"):
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    if "player_name_src" not in colmap: raise KeyError("colmap needs 'player_name_src'")
    missing = [f"{std} -> '{col}'" for std, col in colmap.items() if col not in df.columns]
    if missing: raise KeyError(f"Columns not found: {missing}")
    out = pd.DataFrame({std: df[col] for std, col in colmap.items()})
    out["player_name_src"] = out["player_name_src"].astype(str).str.strip()
    for c in ["base_price_lakhs", "price_lakhs"]:
        out[c] = out[c].map(lambda v: parse_price_to_lakhs(v, price_unit)) if c in out else np.nan
    out["status"] = out["status"].map(_norm_status) if "status" in out else np.nan
    if out["status"].isna().all(): out["status"] = np.where(out["price_lakhs"] > 0, "sold", "unsold")
    out.loc[out["status"] == "unsold", "price_lakhs"] = np.nan
    if "team" in out:
        out["team"] = [standardize_team(t, ipl_season) if (s == "sold" and pd.notna(t)) else np.nan for t, s in zip(out["team"], out["status"])]
    else:
        out["team"] = np.nan
    out["role"] = out["role"].map(_norm_role) if "role" in out else np.nan
    out["is_overseas"] = (out["is_overseas"].map(lambda v: _to_flag(v, ["overseas", "foreign"], ["indian"])) if "is_overseas" in out else np.nan)
    out["is_capped"] = (out["is_capped"].map(lambda v: _to_flag(v, ["capped"], ["uncapped"])) if "is_capped" in out else np.nan)
    out["ipl_season"] = int(ipl_season)
    out["auction_type"] = auction_type
    return out.reindex(columns=STANDARD_COLS)

def stack_auctions(frames):
    df = pd.concat(frames, ignore_index=True)
    dup = df.duplicated(["ipl_season", "player_name_src"], keep=False)
    assert not dup.any(), "duplicate rows found"
    sold = df["status"] == "sold"
    assert df.loc[sold, "price_lakhs"].notna().all(), "some 'sold' rows have no price"
    print(f"stacked {len(df)} rows | sold {int(sold.sum())} | unsold {int((df['status'] == 'unsold').sum())}")
    return df

def _parse_cricsheet_name(name):
    raw = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    tokens = raw.replace(".", " ").split()
    initials = []
    if len(tokens) >= 2 and tokens[0].isalpha() and tokens[0].isupper() and len(tokens[0]) <= 3:
        initials = [c.lower() for c in tokens[0]]
        tokens = tokens[1:]
    name_tokens = [t for t in (re.sub(r"[^a-z]", "", t.lower()) for t in tokens) if t]
    if not name_tokens: name_tokens = ["?"]
    return name_tokens[-1], (initials[0] if initials else name_tokens[0][0]), initials, name_tokens

def _parse_auction_name(name):
    raw = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    tokens = [t for t in re.sub(r"[^a-z\s]", " ", raw.lower()).split() if t]
    if not tokens: tokens = ["?"]
    return tokens, tokens[-1], tokens[0][0]

def build_crosswalk(auctions, roster, review_path=None):
    roster = roster.copy()
    roster["player_id"] = roster["player_id"].astype(str)
    roster["season"] = roster["season"].astype(int)
    players = roster.groupby("player_id").agg(player_name=("player_name", lambda s: s.mode().iat[0])).reset_index()
    parsed = players["player_name"].map(_parse_cricsheet_name)
    players["surname"] = [p[0] for p in parsed]
    players["initial"] = [p[1] for p in parsed]
    players["initials"] = [p[2] for p in parsed]
    players["name_tokens"] = [p[3] for p in parsed]
    name_of = players.set_index("player_id")["player_name"].to_dict()
    seasons_of = roster.groupby("player_id")["season"].apply(set).to_dict()
    teams_in = roster.groupby(["player_id", "season"])["team"].apply(set).to_dict()
    by_key = players.groupby(["surname", "initial"])["player_id"].apply(list).to_dict()

    def active(pid, season): return any(season - RECENT <= s <= season for s in seasons_of[pid])
    def suggest(pids): return " | ".join(f"{p}:{name_of[p]}" for p in pids)

    def match_row(src_name, season, team):
        tokens, surname, initial = _parse_auction_name(src_name)
        cands = by_key.get((surname, initial), [])
        if len(cands) == 1:
            pid = cands[0]
            return (pid, "unique", 1, "") if active(pid, season) else (None, "stale_unique", 1, suggest([pid]))
        if len(cands) >= 2:
            on_team = [p for p in cands if pd.notna(team) and team in teams_in.get((p, season), set())]
            if len(on_team) == 1: return on_team[0], "team_confirmed", len(cands), ""
            recent = [p for p in cants if active(p, season)] if 'cants' in locals() else [p for p in cands if active(p, season)]
            if len(recent) == 1: return recent[0], "activity", len(cands), ""
            return None, "ambiguous", len(cands), suggest(recent or cands)
        tokset, firsts = set(tokens), {t[0] for t in tokens}
        hits = [r.player_id for r in players.itertuples() if active(r.player_id, season) and set(r.name_tokens) <= tokset and set(r.initials) <= firsts]
        if len(hits) == 1: return hits[0], "token_match", 0, ""
        if len(hits) > 1: return None, "ambiguous", len(hits), suggest(hits)
        pool = [r for r in players.itertuples() if active(r.player_id, season) and r.initial == initial]
        scored = sorted(((SequenceMatcher(None, r.surname, surname).ratio(), r.player_id) for r in pool), reverse=True)
        if scored and scored[0][0] >= 0.90 and (len(scored) == 1 or scored[1][0] < 0.90): return scored[0][1], "fuzzy_auto", 0, ""
        if scored and scored[0][0] >= 0.75: return None, "fuzzy_review", 0, suggest([p for sc, p in scored[:3] if sc >= 0.75])
        return None, "no_match", 0, ""

    rows = []
    for r in auctions.itertuples():
        pid, method, n, sug = match_row(r.player_name_src, int(r.ipl_season), r.team)
        rows.append({"ipl_season": int(r.ipl_season), "player_name_src": r.player_name_src, "team": r.team,
                     "status": r.status, "player_id": pid, "match_method": method, "n_candidates": n, "suggestions": sug})
    cw = pd.DataFrame(rows)
    print("match methods:", cw["match_method"].value_counts().to_dict())
    if review_path is not None:
        review = cw[~cw["match_method"].isin(ACCEPTED)].sort_values(["match_method", "ipl_season"])
        review.to_csv(review_path, index=False)
        print(f"{len(review)} rows need a look -> {review_path}")
    return cw

def apply_overrides(crosswalk, path):
    ov = pd.read_csv(path, dtype={"player_id": str})
    cw = crosswalk.copy()
    for r in ov.itertuples():
        hit = (cw["ipl_season"] == r.ipl_season) & (cw["player_name_src"] == r.player_name_src)
        if not hit.any(): raise KeyError(f"override row not found: {r.ipl_season} / {r.player_name_src}")
        cw.loc[hit, ["player_id", "match_method"]] = [r.player_id, "manual"]
    return cw

def attach_player_ids(auctions, crosswalk):
    cw = crosswalk[["ipl_season", "player_name_src", "player_id", "match_method"]]
    out = auctions.merge(cw, on=["ipl_season", "player_name_src"], how="left", validate="1:1")
    print(f"rows with a player_id: {out['player_id'].notna().sum()} of {len(out)}")
    return out

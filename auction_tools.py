import re
import pandas as pd
from build_roster import clean_team_name


def _norm_name(val) -> str:
    s = str(val or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _name_parts(norm_val: str):
    parts = norm_val.split()
    if not parts:
        return [], "", ""
    return parts, parts[0], parts[-1]


def _initials_set(parts):
    # Collects first letters of all name tokens (handles e.g. "MS Dhoni" -> {'m', 's'}, "R Ravindra" -> {'r'})
    return {p[0] for p in parts if p}


def build_crosswalk(table, roster, review_path=None):
    matched_rows = []
    unmatched_rows = []

    season_col = next((c for c in ["ipl_season", "season", "year"] if c in roster.columns), None)
    team_col = next((c for c in ["team", "franchise"] if c in roster.columns), None)
    name_col = next((c for c in ["player_name", "name"] if c in roster.columns), None)

    work_roster = roster.copy()
    work_roster["_norm_name"] = work_roster[name_col].apply(_norm_name) if name_col else ""
    work_roster["_team_clean"] = work_roster[team_col].apply(clean_team_name) if team_col else ""
    work_roster["_season_num"] = pd.to_numeric(work_roster[season_col], errors="coerce").fillna(-1) if season_col else -1
    work_roster["_matches_num"] = pd.to_numeric(work_roster["matches"], errors="coerce").fillna(0) if "matches" in work_roster.columns else 0

    # Sort so latest season and higher match counts come first when resolving ties
    work_roster = work_roster.sort_values(["_season_num", "_matches_num"], ascending=[False, False])

    src_col = "player_name_src" if "player_name_src" in table.columns else "player_name"

    for _, row in table.iterrows():
        raw_name = row.get(src_col, "")
        norm_src = _norm_name(raw_name)
        src_parts, src_first, src_last = _name_parts(norm_src)
        src_initials = _initials_set(src_parts)
        team_clean = clean_team_name(row["team"]) if "team" in table.columns and pd.notna(row.get("team")) else ""

        chosen_pid = None
        method = "unmatched"

        # 1. Exact normalized name + team match across full roster
        if norm_src and team_clean:
            m1 = work_roster[(work_roster["_norm_name"] == norm_src) & (work_roster["_team_clean"] == team_clean)]
            if not m1.empty:
                chosen_pid = m1.iloc[0]["player_id"]
                method = "exact_name_team"

        # 2. Exact normalized name match across full roster
        if chosen_pid is None and norm_src:
            m2 = work_roster[work_roster["_norm_name"] == norm_src]
            if not m2.empty:
                chosen_pid = m2.iloc[0]["player_id"]
                method = "exact_name_hist"

        # 3. Last name + initial compatibility across full roster
        if chosen_pid is None and src_last:
            def _compatible(r_norm):
                r_parts, r_first, r_last = _name_parts(r_norm)
                if r_last != src_last:
                    return False
                r_initials = _initials_set(r_parts)
                # Match if initial token appears in initials or first characters align
                if src_first and r_first and (src_first[0] == r_first[0]):
                    return True
                if len(src_first) == 1 and src_first[0] in r_initials:
                    return True
                if len(r_first) == 1 and r_first[0] in src_initials:
                    return True
                # Handle multi-letter Cricsheet initials like PVD (Dushmantha) or PMD (Kamindu)
                if len(r_first) >= 2 and len(src_first) >= 2 and src_first[0] in r_first[1:]:
                    return True
                return False

            cand = work_roster[work_roster["_norm_name"].apply(_compatible)]
            if not cand.empty:
                unique_pids = cand["player_id"].dropna().unique().tolist()
                if len(unique_pids) == 1:
                    chosen_pid = unique_pids[0]
                    method = "initial_surname_unique"
                else:
                    team_cand = cand[cand["_team_clean"] == team_clean] if team_clean else cand.iloc[0:0]
                    if not team_cand.empty:
                        chosen_pid = team_cand.iloc[0]["player_id"]
                        method = "initial_surname_team"
                    else:
                        # Pick highest-exposure historical player for that surname + initial
                        agg_pid = (
                            cand.groupby("player_id", as_index=False)
                            .agg(tot_m=("_matches_num", "sum"), max_s=("_season_num", "max"))
                            .sort_values(["max_s", "tot_m"], ascending=[False, False])
                        )
                        if not agg_pid.empty:
                            chosen_pid = agg_pid.iloc[0]["player_id"]
                            method = "initial_surname_recent"

        row_dict = row.to_dict()
        if src_col != "player_name_src":
            row_dict["player_name_src"] = raw_name

        if pd.notna(chosen_pid) and chosen_pid is not None:
            matched_rows.append({**row_dict, "player_id": chosen_pid, "match_method": method})
        else:
            matched_rows.append({**row_dict, "player_id": None, "match_method": "unmatched"})
            unmatched_rows.append(row_dict)

    result_df = pd.DataFrame(matched_rows)
    if review_path:
        if unmatched_rows:
            pd.DataFrame(unmatched_rows).to_csv(review_path, index=False)
        else:
            pd.DataFrame(columns=list(unmatched_rows[0].keys()) if unmatched_rows else ["player_name_src"]).to_csv(review_path, index=False)

    return result_df

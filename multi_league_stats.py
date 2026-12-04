import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


KNOWN_PACE = {
    "Gerald Coetzee", "G Coetzee", "Anrich Nortje", "A Nortje", "Jaydev Unadkat", "JD Unadkat",
    "Luke Wood", "L Wood", "David Payne", "DA Payne", "Matheesha Pathirana", "M Pathirana",
    "Trent Boult", "TA Boult", "Avesh Khan", "Deepak Chahar", "DL Chahar", "Mustafizur Rahman",
    "Tushar Deshpande", "TU Deshpande", "Akash Madhwal", "Akash Deep", "Lockie Ferguson",
    "LH Ferguson", "Matt Henry", "MJ Henry", "Spencer Johnson", "SH Johnson", "Zak Foulkes",
    "ZG Foulkes", "Mangesh Yadav", "Naman Tiwari", "Kuldip Yadav", "Amit Kumar", "Aman Khan",
}

KNOWN_SPIN = {
    "Rehan Ahmed", "Wanindu Hasaranga", "PWH de Silva", "AM Ghazanfar", "Mohammad Ghazanfar",
    "George Linde", "GF Linde", "Rachin Ravindra", "R Ravindra", "MJ Suthar", "DS Rathi",
    "Adil Rashid", "AU Rashid", "Adam Zampa", "A Zampa", "Akeal Hosein", "AJ Hosein",
    "Keshav Maharaj", "KA Maharaj", "Tabraiz Shamsi", "T Shamsi", "Maheesh Theekshana",
    "M Theekshana", "Mujeeb Ur Rahman", "Noor Ahmad", "Qais Ahmad", "Gudakesh Motie",
    "G Motie", "Roston Chase", "RL Chase", "Mitchell Santner", "MJ Santner", "Ish Sodhi",
    "IS Sodhi", "Michael Bracewell", "MG Bracewell", "Liam Livingstone", "LS Livingstone",
    "Moeen Ali", "MM Ali", "Sikandar Raza", "Dunith Wellalage", "DN Wellalage",
    "Jeffrey Vandersay", "JJ Vandersay", "Charith Asalanka", "KIC Asalanka", "Imad Wasim",
    "Shadab Khan", "Abrar Ahmed", "Mohammad Nawaz", "Usama Mir", "Sufiyan Muqeem",
    "Rahul Chahar", "RD Chahar", "Ravi Bishnoi", "Karn Sharma", "KV Sharma", "Piyush Chawla",
    "PP Chawla", "Amit Mishra", "Suyash Sharma", "Mayank Markande", "M Markande",
    "R Sai Kishore", "Sai Kishore", "Shahbaz Ahmed", "Washington Sundar", "Harpreet Brar",
    "Shreyas Gopal", "S Gopal", "Murugan Ashwin", "M Ashwin", "Jagadeesha Suchith",
    "J Suchith", "Anukul Roy", "AS Roy", "Swapnil Singh", "Vivrant Sharma", "Tanveer Sangha",
    "T Sangha", "Todd Murphy", "Matthew Kuhnemann", "MP Kuhnemann", "Ashton Agar", "AC Agar",
}


def surname_initial_key(s):
    parts = re.sub(r"[^a-zA-Z\s]", "", str(s)).strip().lower().split()
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0][0]}_{parts[-1]}"


def parse_match(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    info = doc.get("info", {})
    if info.get("gender") != "male":
        return None
    if not any(str(d).startswith("2026") for d in info.get("dates", [])):
        return None

    registry = info.get("registry", {}).get("people", {})
    stats = defaultdict(lambda: {
        "matches": set(),
        "runs": 0,
        "balls": 0,
        "dismissals": 0,
        "fours": 0,
        "sixes": 0,
        "wickets": 0,
        "balls_bowled": 0,
        "runs_conceded": 0,
        "stumpings": 0,
        "catches": 0,
        "bat_positions": [],
    })

    match_id = json_path.stem
    for team, players in info.get("players", {}).items():
        for p in players:
            pid = registry.get(p, p)
            stats[pid]["name"] = p
            stats[pid]["matches"].add(match_id)

    for inn in doc.get("innings", []):
        seen_batters = []
        for over in inn.get("overs", []):
            for d in over.get("deliveries", []):
                batter = d.get("batter")
                bowler = d.get("bowler")
                b_id = registry.get(batter, batter)
                w_id = registry.get(bowler, bowler)

                if b_id not in seen_batters:
                    seen_batters.append(b_id)
                    stats[b_id]["bat_positions"].append(len(seen_batters))

                runs = d.get("runs", {})
                bat_r = runs.get("batter", 0)
                tot_r = runs.get("total", 0)
                extras = d.get("extras", {})

                stats[b_id]["runs"] += bat_r
                if "wides" not in extras:
                    stats[b_id]["balls"] += 1
                if bat_r == 4:
                    stats[b_id]["fours"] += 1
                elif bat_r == 6:
                    stats[b_id]["sixes"] += 1

                if "wides" not in extras and "noballs" not in extras:
                    stats[w_id]["balls_bowled"] += 1
                bowler_conceded = tot_r - extras.get("byes", 0) - extras.get("legbyes", 0)
                stats[w_id]["runs_conceded"] += bowler_conceded

                for wk in d.get("wickets", []):
                    kind = wk.get("kind", "")
                    out_player = wk.get("player_out")
                    if out_player:
                        out_id = registry.get(out_player, out_player)
                        stats[out_id]["dismissals"] += 1
                    if kind not in {"run out", "retired hurt", "retired out", "obstructing the field"}:
                        stats[w_id]["wickets"] += 1
                    for fldr in wk.get("fielders", []):
                        fname = fldr.get("name")
                        if fname:
                            f_id = registry.get(fname, fname)
                            if kind == "stumped":
                                stats[f_id]["stumpings"] += 1
                            elif kind == "caught":
                                stats[f_id]["catches"] += 1

    return stats


def infer_role_bucket(row, pace_keys, spin_keys):
    name = str(row["player_name"])
    ikey = surname_initial_key(name)
    if name in KNOWN_PACE or ikey in pace_keys:
        return "PACE"
    if name in KNOWN_SPIN or ikey in spin_keys:
        return "SPIN"
    if row["stumpings"] >= 1 or (row["catches"] >= 6 and row["balls_bowled_total"] == 0):
        return "WK"
    overs = row["balls_bowled_total"] / 6.0
    bat_balls = row["balls_total"]
    if overs >= 8 and bat_balls >= 60 and row["runs_total"] >= 90:
        return "MID_AR"
    if overs >= 8:
        return "PACE"
    avg_pos = row["avg_bat_pos"] if pd.notna(row["avg_bat_pos"]) else 4.0
    if avg_pos <= 3.5:
        return "TOP_BAT"
    return "MID_AR"


def build_engineered_table(project_dir):
    project_dir = Path(project_dir)
    data_dir = project_dir / "data"
    leagues = ["ipl", "smat", "ilt20", "t20i", "sa20", "bbl", "cpl"]

    pace_keys = {surname_initial_key(n) for n in KNOWN_PACE}
    spin_keys = {surname_initial_key(n) for n in KNOWN_SPIN}

    raw_rows = []
    for lg in leagues:
        ldir = data_dir / lg
        if not ldir.exists():
            continue
        agg = defaultdict(lambda: {
            "name": "",
            "matches": 0,
            "runs": 0,
            "balls": 0,
            "dismissals": 0,
            "wickets": 0,
            "balls_bowled": 0,
            "runs_conceded": 0,
            "stumpings": 0,
            "catches": 0,
            "bat_positions": [],
        })
        for jf in ldir.glob("*.json"):
            mstats = parse_match(jf)
            if not mstats:
                continue
            for pid, s in mstats.items():
                agg[pid]["name"] = s.get("name", agg[pid]["name"])
                agg[pid]["matches"] += len(s["matches"])
                for col in ["runs", "balls", "dismissals", "wickets", "balls_bowled", "runs_conceded", "stumpings", "catches"]:
                    agg[pid][col] += s[col]
                agg[pid]["bat_positions"].extend(s["bat_positions"])

        for pid, s in agg.items():
            raw_rows.append({
                "player_id": pid,
                "player_name": s["name"],
                "league": lg,
                "matches": s["matches"],
                "runs": s["runs"],
                "balls": s["balls"],
                "dismissals": s["dismissals"],
                "wickets": s["wickets"],
                "balls_bowled": s["balls_bowled"],
                "runs_conceded": s["runs_conceded"],
                "stumpings": s["stumpings"],
                "catches": s["catches"],
                "avg_bat_pos": np.mean(s["bat_positions"]) if s["bat_positions"] else np.nan,
            })

    df_lg = pd.DataFrame(raw_rows)

    # Separate 2026 IPL vs 2026 Other T20 Leagues/T20Is
    ipl_2026 = df_lg[df_lg["league"] == "ipl"].set_index("player_id")
    other_2026 = df_lg[df_lg["league"] != "ipl"].groupby("player_id", as_index=False).agg(
        player_name=("player_name", "last"),
        other_leagues=("league", lambda x: ",".join(sorted(set(x)))),
        other_matches=("matches", "sum"),
        other_runs=("runs", "sum"),
        other_balls=("balls", "sum"),
        other_dismissals=("dismissals", "sum"),
        other_wickets=("wickets", "sum"),
        other_balls_bowled=("balls_bowled", "sum"),
        other_runs_conceded=("runs_conceded", "sum"),
        stumpings=("stumpings", "sum"),
        catches=("catches", "sum"),
        avg_bat_pos=("avg_bat_pos", "mean"),
    ).set_index("player_id")

    # Career IPL matches (up to 2026) and 2025 IPL stats from player_season_stats.csv
    hist = pd.read_csv(project_dir / "player_season_stats.csv")
    career_ipl = hist.groupby("player_id", as_index=False).agg(
        hist_name=("player_name", "last"),
        career_ipl_matches=("matches", "sum"),
    ).set_index("player_id")
    ipl_2025 = hist[hist["season"] == 2025].drop_duplicates("player_id").set_index("player_id")

    all_pids = sorted(set(ipl_2026.index) | set(other_2026.index) | set(career_ipl.index))
    final_rows = []

    for pid in all_pids:
        c_ipl = int(career_ipl.loc[pid, "career_ipl_matches"]) if pid in career_ipl.index else 0
        m_ipl26 = int(ipl_2026.loc[pid, "matches"]) if pid in ipl_2026.index else 0
        m_oth26 = int(other_2026.loc[pid, "other_matches"]) if pid in other_2026.index else 0
        m_ipl25 = int(ipl_2025.loc[pid, "matches"]) if pid in ipl_2025.index else 0

        if m_ipl26 == 0 and m_oth26 == 0:
            continue

        # Assign exact experience tier & weights from your notebook rules
        if c_ipl == 0 and m_ipl26 == 0:
            tier = "0_IPL"
            w26, w25, w_oth = 0.00, 0.00, 1.00
        elif c_ipl > 0 and m_ipl26 == 0:
            tier = "PAST_IPL_ZERO_2026"
            w26, w25, w_oth = 0.00, 0.00, 1.00
        elif c_ipl < 20:
            tier = "UNDER_20_IPL"
            w26, w25, w_oth = 0.40, 0.00, 0.60
        elif c_ipl <= 80:
            tier = "20_TO_80_IPL"
            w26, w25, w_oth = 0.60, 0.00, 0.40
        else:
            tier = "OVER_80_IPL"
            w26, w25, w_oth = 0.55, 0.25, 0.20

        # Renormalize active weights if player didn't play one of the buckets
        if m_ipl26 == 0:
            w26 = 0.0
        if m_ipl25 == 0:
            w25 = 0.0
        if m_oth26 == 0:
            w_oth = 0.0
        w_sum = w26 + w25 + w_oth
        if w_sum == 0:
            continue
        w26, w25, w_oth = w26 / w_sum, w25 / w_sum, w_oth / w_sum

        def get_bucket_rates(runs, balls, dismissals, wkts, b_bowled, r_conc, matches):
            m = max(matches, 1)
            sr = (runs * 100.0 / balls) if balls > 0 else 0.0
            bat_avg = (runs / max(dismissals, 1)) if balls > 0 else 0.0
            econ = (r_conc * 6.0 / b_bowled) if b_bowled > 0 else 9.2
            return runs / m, sr, bat_avg, wkts / m, econ

        r26 = get_bucket_rates(
            ipl_2026.loc[pid, "runs"], ipl_2026.loc[pid, "balls"], ipl_2026.loc[pid, "dismissals"],
            ipl_2026.loc[pid, "wickets"], ipl_2026.loc[pid, "balls_bowled"], ipl_2026.loc[pid, "runs_conceded"], m_ipl26
        ) if m_ipl26 > 0 else (0, 0, 0, 0, 9.2)

        r25 = get_bucket_rates(
            ipl_2025.loc[pid, "runs"], ipl_2025.loc[pid, "balls_faced"], max(int(ipl_2025.loc[pid, "matches"] * 0.7), 1),
            ipl_2025.loc[pid, "wickets"], ipl_2025.loc[pid, "balls_bowled"], ipl_2025.loc[pid, "runs_conceded"], m_ipl25
        ) if m_ipl25 > 0 else (0, 0, 0, 0, 9.2)

        roth = get_bucket_rates(
            other_2026.loc[pid, "other_runs"], other_2026.loc[pid, "other_balls"], other_2026.loc[pid, "other_dismissals"],
            other_2026.loc[pid, "other_wickets"], other_2026.loc[pid, "other_balls_bowled"], other_2026.loc[pid, "other_runs_conceded"], m_oth26
        ) if m_oth26 > 0 else (0, 0, 0, 0, 9.2)

        rpm = w26 * r26[0] + w25 * r25[0] + w_oth * roth[0]
        sr = w26 * r26[1] + w25 * r25[1] + w_oth * roth[1]
        bat_avg = w26 * r26[2] + w25 * r25[2] + w_oth * roth[2]
        wpm = w26 * r26[3] + w25 * r25[3] + w_oth * roth[3]
        econ = w26 * r26[4] + w25 * r25[4] + w_oth * roth[4]

        # Notebook metric hierarchy: Batters (SR > Batting Avg), Bowlers (Economy & Wickets)
        bat_score = (sr / 130.0) * 0.65 * rpm + (bat_avg / 28.0) * 0.35 * rpm
        bowl_score = wpm * 24.0 * (8.5 / max(econ, 5.5))
        total_impact = bat_score + bowl_score

        name = (
            ipl_2026.loc[pid, "player_name"] if pid in ipl_2026.index
            else (other_2026.loc[pid, "player_name"] if pid in other_2026.index else career_ipl.loc[pid, "hist_name"])
        )
        runs_tot = (int(ipl_2026.loc[pid, "runs"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "other_runs"]) if pid in other_2026.index else 0)
        balls_tot = (int(ipl_2026.loc[pid, "balls"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "other_balls"]) if pid in other_2026.index else 0)
        wkts_tot = (int(ipl_2026.loc[pid, "wickets"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "other_wickets"]) if pid in other_2026.index else 0)
        bb_tot = (int(ipl_2026.loc[pid, "balls_bowled"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "other_balls_bowled"]) if pid in other_2026.index else 0)
        stump = (int(ipl_2026.loc[pid, "stumpings"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "stumpings"]) if pid in other_2026.index else 0)
        catch = (int(ipl_2026.loc[pid, "catches"]) if pid in ipl_2026.index else 0) + (int(other_2026.loc[pid, "catches"]) if pid in other_2026.index else 0)
        avg_pos = other_2026.loc[pid, "avg_bat_pos"] if pid in other_2026.index else (ipl_2026.loc[pid, "avg_bat_pos"] if pid in ipl_2026.index else 4.0)

        final_rows.append({
            "player_id": pid,
            "player_name": name,
            "experience_tier": tier,
            "career_ipl_matches": c_ipl,
            "ipl_2026_matches": m_ipl26,
            "other_2026_matches": m_oth26,
            "other_leagues": other_2026.loc[pid, "other_leagues"] if pid in other_2026.index else "",
            "runs_total": runs_tot,
            "balls_total": balls_tot,
            "wickets_total": wkts_tot,
            "balls_bowled_total": bb_tot,
            "stumpings": stump,
            "catches": catch,
            "avg_bat_pos": avg_pos,
            "weighted_rpm": round(rpm, 2),
            "weighted_sr": round(sr, 2),
            "weighted_bat_avg": round(bat_avg, 2),
            "weighted_wpm": round(wpm, 2),
            "weighted_econ": round(econ, 2),
            "bat_impact": round(bat_score, 2),
            "bowl_impact": round(bowl_score, 2),
            "total_impact": round(total_impact, 2),
        })

    df_out = pd.DataFrame(final_rows)
    df_out["role_bucket"] = df_out.apply(lambda r: infer_role_bucket(r, pace_keys, spin_keys), axis=1)

    out_path = project_dir / "player_2027_engineered_features.csv"
    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} players to {out_path.name}")
    print("\n=== Experience Tier Breakdown ===")
    print(df_out["experience_tier"].value_counts())
    print("\n=== Role Bucket Breakdown ===")
    print(df_out["role_bucket"].value_counts())
    print("\n=== Verification Check (Coetzee, Unadkat, Pathirana, Boult) ===")
    check = df_out[df_out["player_name"].str.contains("Coetzee|Unadkat|Pathirana|Boult|Nortje", case=False, na=False)]
    print(check[["player_name", "role_bucket", "experience_tier", "weighted_sr", "weighted_bat_avg", "weighted_wpm", "weighted_econ", "total_impact"]].to_string(index=False))


if __name__ == "__main__":
    build_engineered_table(r"D:\DataScience_Classes\IPL_Auction_Project")

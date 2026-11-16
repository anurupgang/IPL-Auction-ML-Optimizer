import pandas as pd
import numpy as np

print("Building cumulative player features through IPL 2026...")

# 1. Load master comprehensive stats
stats = pd.read_csv("player_season_stats_comprehensive.csv")

# 2. Create a stable unique player_id based on cleaned player name
stats['player_id'] = stats['player_name'].str.lower().str.strip().str.replace(r'\s+', '_', regex=True)

# Sort by player and season
stats = stats.sort_values(['player_id', 'season'])

# 3. Compute total career stats up through IPL 2026 for the 2027 auction snapshot
features_list = []
for pid, group in stats.groupby('player_id'):
    total_matches = len(group)
    total_runs = group['runs'].sum()
    total_balls = group['balls'].sum()
    total_wickets = group['wickets'].sum()
    total_balls_bowled = group['balls_bowled'].sum()
    total_runs_conceded = group['runs_conceded'].sum()
    
    # Assign snapshot for IPL 2027 auction (evaluating career up through 2026)
    snapshot = pd.DataFrame([{
        'player_id': pid,
        'player_name': group['player_name'].iloc[-1], # latest name variant
        'ipl_season': 2027,
        'prior_matches': total_matches,
        'prior_runs': total_runs,
        'prior_balls': total_balls,
        'prior_wickets': total_wickets,
        'prior_balls_bowled': total_balls_bowled,
        'prior_runs_conceded': total_runs_conceded,
    }])
    features_list.append(snapshot)

features_df = pd.concat(features_list, ignore_index=True)

# Calculate derived rate features safely
features_df['prior_batting_sr'] = np.where(features_df['prior_balls'] > 0, (features_df['prior_runs'] / features_df['prior_balls']) * 100, 0)
features_df['prior_bowling_econ'] = np.where(features_df['prior_balls_bowled'] > 0, (features_df['prior_runs_conceded'] / features_df['prior_balls_bowled']) * 6, 0)

# Save the unified 2027 feature snapshot table
features_df.to_csv("player_features.csv", index=False)
print(f"Successfully generated 2027 feature snapshot! Shape: {features_df.shape}")
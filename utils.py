import pandas as pd
import numpy as np

def score_pool(pool_csv_path, model_layer1, model_layer2=None):
    print(f"Loading auction pool from {pool_csv_path}...")
    pool_df = pd.read_csv(pool_csv_path)

    pool_df['player_id'] = pool_df['player_name'].str.lower().str.strip().str.replace(r'\s+', '_', regex=True)
    pool_df['ipl_season'] = 2027

    features_df = pd.read_csv("player_features.csv")
    if 'player_name' in features_df.columns:
        features_df = features_df.drop(columns=['player_name'])

    scored_df = pd.merge(pool_df, features_df, on=["player_id", "ipl_season"], how="left", validate="m:1")
    scored_df['has_ipl_history'] = scored_df['career_seasons_played'].notna().astype(int)

    feature_cols = [c for c in features_df.columns if c not in ['player_id', 'ipl_season']]
    scored_df[feature_cols] = scored_df[feature_cols].fillna(0)

    X_pool = scored_df[feature_cols]
    scored_df['predicted_price_l1'] = model_layer1.predict(X_pool)
    if model_layer2 is not None:
        scored_df['franchise_fit_score'] = model_layer2.predict(X_pool)

    print("Pool scoring completed successfully!")
    return scored_df

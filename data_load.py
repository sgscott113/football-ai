"""
Fantasy Football RB Points Prediction - Part 1: Data Acquisition
This script downloads and preprocesses NFL running back data for fantasy point prediction.
"""

import pandas as pd
import requests

from config import DATA_DIR, RAW_DIR, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON

# Configuration
YEARS = [*TRAIN_SEASONS, VAL_SEASON, TEST_SEASON]
POSITION = 'RB'
MIN_GAMES = 8  # Minimum games played to include a player
SEQUENCE_LENGTH = 8  # Number of previous weeks to use for prediction

# Weekly player stats published by nflverse, one file per season
STATS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "stats_player/stats_player_week_{year}.csv"
)

REQUIRED_COLUMNS = [
    'player_id', 'player_name', 'position', 'season', 'week', 'opponent_team', 'team',
    'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets',
    'receiving_yards', 'receiving_tds', 'fantasy_points_ppr',
]

STAT_COLUMNS = [
    'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets',
    'receiving_yards', 'receiving_tds', 'fantasy_points_ppr',
]

def download_season(year, refresh=False):
    """Return the path to one season's raw CSV, downloading it if it isn't cached"""
    path = RAW_DIR / f"stats_player_week_{year}.csv"
    if path.exists() and not refresh:
        print(f"  {year}: using cached {path}")
        return path

    url = STATS_URL.format(year=year)
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Could not download {year} player stats from {url}: {e}") from e

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted write never leaves a partial cached file
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    print(f"  {year}: downloaded {len(response.content) / 1e6:.1f} MB")
    return path

def load_raw_data(years=YEARS, refresh=False):
    """
    Load weekly player stats from nflverse.

    Raises if any season is unavailable or malformed; never substitutes other data.
    """
    print("Loading NFL data from nflverse...")

    seasons = []
    for year in years:
        path = download_season(year, refresh=refresh)
        season_df = pd.read_csv(path, low_memory=False)

        missing = [c for c in REQUIRED_COLUMNS if c not in season_df.columns]
        if missing:
            raise ValueError(f"{path} is missing expected columns: {missing}")
        if set(season_df['season'].unique()) != {year}:
            raise ValueError(f"{path} does not contain exactly the {year} season")

        seasons.append(season_df[REQUIRED_COLUMNS])

    weekly_data = pd.concat(seasons, ignore_index=True)
    print(f"Total player-week records: {len(weekly_data)}")
    return weekly_data

def filter_and_clean(weekly_data):
    """Filter to RBs and tidy the columns used downstream"""
    print(f"\nFiltering to {POSITION} position...")

    rb_clean = weekly_data[weekly_data['position'] == POSITION].drop(columns='position')
    rb_clean = rb_clean.rename(columns={'team': 'recent_team'})

    # Remove rows with missing critical data; a missing stat means none was recorded
    rb_clean = rb_clean.dropna(subset=['player_id', 'season', 'week'])
    rb_clean[STAT_COLUMNS] = rb_clean[STAT_COLUMNS].fillna(0)

    duplicates = rb_clean.duplicated(subset=['player_id', 'season', 'week']).sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate player-week rows")

    print(f"Cleaned data: {len(rb_clean)} RB-week records")
    return rb_clean

def filter_relevant_players(rb_clean):
    """Keep only RBs who played enough games to have meaningful data"""
    # Count games per player per season
    games_per_player = rb_clean.groupby(['player_id', 'season']).size().reset_index(name='games')
    
    # Filter to players with minimum games in at least one season
    active_players = games_per_player[games_per_player['games'] >= MIN_GAMES]['player_id'].unique()
    
    rb_filtered = rb_clean[rb_clean['player_id'].isin(active_players)].copy()
    
    print(f"Kept {len(active_players)} players with at least {MIN_GAMES} games")
    print(f"Final dataset: {len(rb_filtered)} records")
    
    return rb_filtered

def create_sequences(rb_filtered):
    """
    Create sequences of past performances for each prediction
    For each week, use previous SEQUENCE_LENGTH weeks as features
    """
    print(f"\nCreating sequences of length {SEQUENCE_LENGTH}...")
    
    sequences = []
    
    # Group by player and season
    for (player_id, season), group in rb_filtered.groupby(['player_id', 'season']):
        # Sort by week
        group = group.sort_values('week')
        
        # For each week (starting from week SEQUENCE_LENGTH + 1)
        for i in range(SEQUENCE_LENGTH, len(group)):
            # Get previous SEQUENCE_LENGTH weeks as features
            history = group.iloc[i-SEQUENCE_LENGTH:i]
            
            # Current week is the target
            target_week = group.iloc[i]
            
            # Create feature dictionary
            sequence_data = {
                'player_id': player_id,
                'player_name': target_week['player_name'],
                'season': season,
                'target_week': target_week['week'],
                'opponent': target_week['opponent_team'],
                'team': target_week['recent_team'],
                'target_points': target_week['fantasy_points_ppr']
            }
            
            # Add historical features (flattened sequence)
            for j, (idx, row) in enumerate(history.iterrows()):
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_carries'] = row['carries']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_rush_yds'] = row['rushing_yards']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_rush_tds'] = row['rushing_tds']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_targets'] = row['targets']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_rec_yds'] = row['receiving_yards']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_rec_tds'] = row['receiving_tds']
                sequence_data[f'week_minus_{SEQUENCE_LENGTH-j}_points'] = row['fantasy_points_ppr']
            
            sequences.append(sequence_data)
    
    sequences_df = pd.DataFrame(sequences)
    print(f"Created {len(sequences_df)} training samples")
    
    return sequences_df

def add_tiers(df):
    bust_thr = df["target_points"].quantile(0.25)
    boom_thr = df["target_points"].quantile(0.75)

    def tier(x):
        if x < bust_thr:
            return 0
        elif x > boom_thr:
            return 2
        else:
            return 1

    df["tier"] = df["target_points"].apply(tier)
    return df

def create_train_val_test_split(sequences_df):
    """
    Split data by season to prevent data leakage
    Seasons for each split are set in config.py
    """
    print("\nCreating train/val/test splits...")
    
    train = sequences_df[sequences_df['season'].isin(TRAIN_SEASONS)].copy()
    val = sequences_df[sequences_df['season'] == VAL_SEASON].copy()
    test = sequences_df[sequences_df['season'] == TEST_SEASON].copy()
    
    print(f"Train: {len(train)} samples ({train['season'].unique()})")
    print(f"Val: {len(val)} samples ({val['season'].unique()})")
    print(f"Test: {len(test)} samples ({test['season'].unique()})")
    
    return train, val, test

def get_basic_stats(sequences_df):
    """Print basic statistics about the dataset"""
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    
    print(f"\nTotal samples: {len(sequences_df)}")
    print(f"Unique players: {sequences_df['player_id'].nunique()}")
    print(f"Seasons covered: {sorted(sequences_df['season'].unique())}")
    
    print(f"\nTarget variable (fantasy_points_ppr) statistics:")
    print(sequences_df['target_points'].describe())
    
    print(f"\nTop 10 RBs by sample count:")
    print(sequences_df['player_name'].value_counts().head(10))

def main():
    """Main pipeline"""
    print("="*50)
    print("FANTASY FOOTBALL RB PREDICTION - DATA PIPELINE")
    print("="*50)
    
    # Step 1: Load data
    weekly_data = load_raw_data()
    
    # Step 2: Clean and filter
    rb_clean = filter_and_clean(weekly_data)
    rb_filtered = filter_relevant_players(rb_clean)
    
    # Step 3: Create sequences
    sequences_df = create_sequences(rb_filtered)
    
    # Step 4: Add tiers
    sequences_df = add_tiers(sequences_df)
    
    # Step 5: Get statistics
    get_basic_stats(sequences_df)
    
    # Step 6: Create splits
    train, val, test = create_train_val_test_split(sequences_df)
    
    # Step 7: Save to files
    print(f"\nSaving data to {DATA_DIR}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sequences_df.to_csv(DATA_DIR / 'rb_sequences_full.csv', index=False)
    train.to_csv(DATA_DIR / 'rb_train.csv', index=False)
    val.to_csv(DATA_DIR / 'rb_val.csv', index=False)
    test.to_csv(DATA_DIR / 'rb_test.csv', index=False)
    
    print("\n✓ Data pipeline complete!")
    print("Files saved:")
    print("  - rb_sequences_full.csv (all data)")
    print("  - rb_train.csv (training set)")
    print("  - rb_val.csv (validation set)")
    print("  - rb_test.csv (test set)")
    
    return sequences_df, train, val, test

if __name__ == "__main__":
    sequences_df, train, val, test = main()

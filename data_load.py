"""
Fantasy Football RB Points Prediction - Part 1: Data Acquisition
This script downloads and preprocesses NFL running back data for fantasy point prediction.
"""

from datetime import datetime

import pandas as pd
import requests

from config import DATA_DIR, RAW_DIR, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON

# Configuration
YEARS = [*TRAIN_SEASONS, VAL_SEASON, TEST_SEASON]
POSITION = 'RB'
SEQUENCE_LENGTH = 8  # Number of previous games to use for prediction

# nflverse stat -> name used in the week_minus_N_* feature columns
SEQUENCE_STATS = {
    'carries': 'carries',
    'rushing_yards': 'rush_yds',
    'rushing_tds': 'rush_tds',
    'targets': 'targets',
    'receiving_yards': 'rec_yds',
    'receiving_tds': 'rec_tds',
    'fantasy_points_ppr': 'points',
}

# nflverse publishes each dataset as files attached to a GitHub release
NFLVERSE_URL = "https://github.com/nflverse/nflverse-data/releases/download"

REQUIRED_COLUMNS = [
    'player_id', 'player_name', 'position', 'season', 'season_type', 'week', 'opponent_team', 'team',
    'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets',
    'receiving_yards', 'receiving_tds', 'fantasy_points_ppr',
]

STAT_COLUMNS = [
    'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets',
    'receiving_yards', 'receiving_tds', 'fantasy_points_ppr',
]

def download_file(release, filename, refresh=False):
    """Return the path to an nflverse file, downloading it if it isn't cached"""
    path = RAW_DIR / filename
    if path.exists() and not refresh:
        return path

    url = f"{NFLVERSE_URL}/{release}/{filename}"
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Could not download {url}: {e}") from e

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted write never leaves a partial cached file
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    print(f"  Downloaded {filename} ({len(response.content) / 1e6:.1f} MB)")
    return path

def download_season_file(release, prefix, year):
    """Like download_file, but re-downloads a copy saved before that season was over"""
    filename = f"{prefix}_{year}.csv"
    path = RAW_DIR / filename
    season_over = datetime(year + 1, 3, 1).timestamp()
    stale = path.exists() and path.stat().st_mtime < season_over
    return download_file(release, filename, refresh=stale)

def load_raw_data(years=YEARS):
    """
    Load weekly player stats from nflverse.

    Raises if any season is unavailable or malformed; never substitutes other data.
    """
    print("Loading NFL data from nflverse...")

    seasons = []
    for year in years:
        path = download_season_file("stats_player", "stats_player_week", year)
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
    """Filter to regular-season RB games and tidy the columns used downstream"""
    print(f"\nFiltering to regular-season {POSITION} games...")

    keep = (weekly_data['position'] == POSITION) & (weekly_data['season_type'] == 'REG')
    rb_clean = weekly_data[keep].drop(columns=['position', 'season_type'])
    rb_clean = rb_clean.rename(columns={'team': 'recent_team'})

    # Remove rows with missing critical data; a missing stat means none was recorded
    rb_clean = rb_clean.dropna(subset=['player_id', 'season', 'week'])
    rb_clean[STAT_COLUMNS] = rb_clean[STAT_COLUMNS].fillna(0)

    duplicates = rb_clean.duplicated(subset=['player_id', 'season', 'week']).sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate player-week rows")

    print(f"Cleaned data: {len(rb_clean)} RB-week records")
    return rb_clean

def create_sequences(rb_clean):
    """
    One row per game, with the player's previous SEQUENCE_LENGTH games as features.

    History runs across seasons and only looks backwards. When a player has fewer
    earlier games, the oldest slots are left empty (NaN) and games_available says
    how many are filled. A player's first game has no history, so it gets no row.
    """
    print(f"\nCreating sequences of up to {SEQUENCE_LENGTH} games...")

    games = rb_clean.sort_values(['player_id', 'season', 'week']).reset_index(drop=True)
    by_player = games.groupby('player_id')

    columns = {
        'player_id': games['player_id'],
        'player_name': games['player_name'],
        'season': games['season'],
        'target_week': games['week'],
        'opponent': games['opponent_team'],
        'team': games['recent_team'],
        'target_points': games['fantasy_points_ppr'],
        'games_available': by_player.cumcount().clip(upper=SEQUENCE_LENGTH),
    }
    for k in range(SEQUENCE_LENGTH, 0, -1):
        for stat, short_name in SEQUENCE_STATS.items():
            columns[f'week_minus_{k}_{short_name}'] = by_player[stat].shift(k)

    sequences_df = pd.DataFrame(columns)
    has_history = sequences_df['games_available'] > 0
    print(f"Created {has_history.sum()} samples "
          f"({(~has_history).sum()} first career games in the data have no history)")

    return sequences_df[has_history].reset_index(drop=True)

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
    
    # Step 3: Create sequences
    sequences_df = create_sequences(rb_clean)
    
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

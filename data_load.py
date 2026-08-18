"""
Fantasy Football RB Points Prediction - Part 1: Data Acquisition
This script downloads and preprocesses NFL running back data for fantasy point prediction.
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import io

# Configuration
YEARS = [2021, 2022, 2023, 2024]
POSITION = 'RB'
MIN_GAMES = 8  # Minimum games played to include a player
SEQUENCE_LENGTH = 8  # Number of previous weeks to use for prediction

def load_raw_data():
    """Download weekly player stats from nflverse"""
    print("Downloading NFL data...")
    
    weekly_data = None
    
    # Try multiple data sources
    try:
        # Try nfl-data-py's raw data source (most reliable)
        print("  Attempting nflverse player data...")
        url = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/player_weekly.parquet"
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            weekly_data = pd.read_parquet(io.BytesIO(response.content))
            print(f"  ✓ Successfully downloaded {len(weekly_data)} records from nflverse")
    except Exception as e:
        print(f"  Could not fetch parquet: {e}")
    
    # Try CSV backup
    if weekly_data is None:
        try:
            print("  Attempting CSV backup...")
            url = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/player_weekly.csv"
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                weekly_data = pd.read_csv(io.StringIO(response.text))
                print(f"  ✓ Successfully downloaded {len(weekly_data)} records from CSV")
        except Exception as e:
            print(f"  Could not fetch CSV: {e}")
    
    # Try Pro Football Reference via alternate source
    if weekly_data is None:
        try:
            print("  Attempting alternate NFL stats source...")
            url = "https://raw.githubusercontent.com/FantasyFootballAnalytics/data/master/Season-Aggregate-Stats/NFL_Season_Aggregate_Stats.csv"
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                weekly_data = pd.read_csv(io.StringIO(response.text))
                print(f"  ✓ Successfully downloaded from alternate source")
        except Exception as e:
            print(f"  Could not fetch from alternate source: {e}")
    
    # Final fallback: create test dataset
    if weekly_data is None:
        print("\n  ⚠ Could not fetch real data from any source")
        print("  Creating synthetic test dataset for development...")
        
        # Create more varied synthetic data
        test_data = []
        np.random.seed(42)
        
        rbs = ['J.Taylor', 'D.Henry', 'A.Jones', 'C.Barkley', 'D.Pierce']
        teams = ['IND', 'TEN', 'GB', 'NYG', 'HOU']
        opponents = ['DAL', 'PHI', 'NYE', 'WAS', 'CLE']
        
        for year in YEARS:
            for rb_idx, rb_name in enumerate(rbs):
                team = teams[rb_idx % len(teams)]
                for week in range(1, 18):
                    # Add some realistic variation
                    base_points = np.random.normal(12, 5)
                    carries = max(0, int(np.random.normal(15, 5)))
                    test_data.append({
                        'player_id': 2000 + rb_idx,
                        'player_name': rb_name,
                        'season': year,
                        'week': week,
                        'position': 'RB',
                        'recent_team': team,
                        'opponent_team': opponents[week % len(opponents)],
                        'carries': carries,
                        'rushing_yards': max(0, int(np.random.normal(60, 25))),
                        'rushing_tds': max(0, int(np.random.normal(0.3, 0.5))),
                        'targets': max(0, int(np.random.normal(5, 3))),
                        'receptions': max(0, int(np.random.normal(4, 2))),
                        'receiving_yards': max(0, int(np.random.normal(30, 20))),
                        'receiving_tds': max(0, int(np.random.normal(0.2, 0.4))),
                        'fantasy_points_ppr': max(0, base_points)
                    })
        
        weekly_data = pd.DataFrame(test_data)
        print(f"  Created synthetic dataset with {len(weekly_data)} records ({len(rbs)} players)")
    
    # Filter to requested years
    weekly_data = weekly_data[weekly_data['season'].isin(YEARS)]
    print(f"Total player-week records: {len(weekly_data)}")
    return weekly_data

def filter_and_clean(weekly_data):
    """Filter to RBs and select relevant columns"""
    print(f"\nFiltering to {POSITION} position...")
    
    # Filter to RBs only
    rb_data = weekly_data[weekly_data['position'] == POSITION].copy()
    
    # Map column names to standard names
    column_mapping = {
        'opp_team': 'opponent_team',
        'rush_td': 'rushing_tds',
        'rec_td': 'receiving_tds',
        'fantasy_points': 'fantasy_points_ppr',
        'team': 'recent_team'
    }
    
    rb_data = rb_data.rename(columns=column_mapping)
    
    # Select what we need
    required = ['player_id', 'player_name', 'season', 'week', 'opponent_team', 'recent_team',
                'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets', 
                'receiving_yards', 'receiving_tds', 'fantasy_points_ppr']
    
    existing_cols = [col for col in required if col in rb_data.columns]
    rb_clean = rb_data[existing_cols].copy()
    
    # Handle missing values
    for col in ['carries', 'targets', 'fantasy_points_ppr', 'rushing_yards', 'receiving_yards']:
        if col in rb_clean.columns:
            rb_clean[col] = rb_clean[col].fillna(0)
    
    # Remove rows with missing critical data
    rb_clean = rb_clean.dropna(subset=['player_id', 'season', 'week'])
    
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
    Train: 2021-2022
    Validation: 2023
    Test: 2024
    """
    print("\nCreating train/val/test splits...")
    
    train = sequences_df[sequences_df['season'].isin([2021, 2022])].copy()
    val = sequences_df[sequences_df['season'] == 2023].copy()
    test = sequences_df[sequences_df['season'] == 2024].copy()
    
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
    print("\nSaving data to CSV files...")
    sequences_df.to_csv('final_project2/data/rb_sequences_full.csv', index=False)
    train.to_csv('final_project2/data/rb_train.csv', index=False)
    val.to_csv('final_project2/data/rb_val.csv', index=False)
    test.to_csv('final_project2/data/rb_test.csv', index=False)
    
    print("\n✓ Data pipeline complete!")
    print("Files saved:")
    print("  - rb_sequences_full.csv (all data)")
    print("  - rb_train.csv (training set)")
    print("  - rb_val.csv (validation set)")
    print("  - rb_test.csv (test set)")
    
    return sequences_df, train, val, test

if __name__ == "__main__":
    sequences_df, train, val, test = main()

"""
Download NFL data and build the model inputs for each position.
"""

import numpy as np
import pandas as pd

from config import (
    DATA_DIR, FIRST_SEASON, POSITIONS, SEQUENCE_LENGTH, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON, sequence_features,
)
from download import download_season_file
from features import add_context, add_snap_share, load_context_sources

# Configuration
YEARS = [FIRST_SEASON, *TRAIN_SEASONS, VAL_SEASON, TEST_SEASON]

# nflverse stat -> name used in the week_minus_N_* feature columns
SEQUENCE_STATS = {
    'carries': 'carries',
    'rushing_yards': 'rush_yds',
    'rushing_tds': 'rush_tds',
    'targets': 'targets',
    'receiving_yards': 'rec_yds',
    'receiving_tds': 'rec_tds',
    'fantasy_points_ppr': 'points',
    'offense_pct': 'snap_pct',
    'attempts': 'attempts',
    'passing_yards': 'pass_yds',
    'passing_tds': 'pass_tds',
    'passing_interceptions': 'ints',
    'sacks_suffered': 'sacks',
}

REQUIRED_COLUMNS = [
    'player_id', 'player_name', 'position', 'season', 'season_type', 'week', 'opponent_team', 'team',
    'carries', 'rushing_yards', 'rushing_tds', 'receptions', 'targets',
    'receiving_yards', 'receiving_tds', 'fantasy_points_ppr',
    'attempts', 'passing_yards', 'passing_tds', 'passing_interceptions', 'sacks_suffered',
]

STAT_COLUMNS = REQUIRED_COLUMNS[REQUIRED_COLUMNS.index('carries'):]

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

def filter_and_clean(weekly_data, position):
    """Filter to regular-season games at one position and tidy the columns used downstream"""
    print(f"\nFiltering to regular-season {position} games...")

    keep = (weekly_data['position'] == position) & (weekly_data['season_type'] == 'REG')
    games = weekly_data[keep].drop(columns=['position', 'season_type'])
    games = games.rename(columns={'team': 'recent_team'})

    # Remove rows with missing critical data; a missing stat means none was recorded
    games = games.dropna(subset=['player_id', 'season', 'week'])
    present = [c for c in STAT_COLUMNS if c in games]
    games[present] = games[present].fillna(0)
    # A quarterback's work is his dropbacks and carries; everyone else's, carries and targets
    if position == 'QB':
        games['touches'] = games['attempts'] + games['sacks_suffered'] + games['carries']
    else:
        games['touches'] = games['carries'] + games['targets']

    duplicates = games.duplicated(subset=['player_id', 'season', 'week']).sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate player-week rows")

    print(f"Cleaned data: {len(games)} player-week records")
    return games

def create_sequences(games, without_stats=None, position='RB'):
    """
    One row per player and week, with the previous SEQUENCE_LENGTH games as features.

    without_stats adds player-weeks with no game: ones still to come, or where the
    player sat out. They get a row but never count as history.

    History runs across seasons and only looks backwards. When a player has fewer
    earlier games, the oldest slots are left empty (NaN) and games_available says
    how many are filled. A player's first game has no history, so it gets no row.
    """
    print(f"\nCreating sequences of up to {SEQUENCE_LENGTH} games...")

    games = games.sort_values(['player_id', 'season', 'week']).reset_index(drop=True)
    rows = games[['player_id', 'player_name', 'season', 'week', 'opponent_team', 'recent_team', 'fantasy_points_ppr']]
    rows = rows.rename(columns={
        'week': 'target_week', 'opponent_team': 'opponent', 'recent_team': 'team',
        'fantasy_points_ppr': 'target_points',
    })
    if without_stats is not None:
        extra = without_stats.rename(columns={'week': 'target_week'})
        rows = pd.concat([rows, extra[[c for c in rows.columns if c in extra.columns]]], ignore_index=True)

    # Find each row's latest earlier game, then count back from it
    played = pd.DataFrame({
        'player_id': games['player_id'], 'when': games['season'] * 100 + games['week'],
        'game': games.index, 'so_far': games.groupby('player_id').cumcount() + 1,
    })
    rows['when'] = rows['season'] * 100 + rows['target_week']
    rows = pd.merge_asof(
        rows.sort_values('when', kind='stable'), played.sort_values('when'),
        on='when', by='player_id', allow_exact_matches=False,
    )
    no_history = rows['game'].isna()
    rows = rows[~no_history].sort_values(['player_id', 'when']).reset_index(drop=True)
    latest, so_far = rows['game'].astype(int).to_numpy(), rows['so_far'].astype(int)

    stats = {stat: name for stat, name in SEQUENCE_STATS.items() if name in sequence_features(position)}
    columns = {'games_available': so_far.clip(upper=SEQUENCE_LENGTH)}
    for k in range(SEQUENCE_LENGTH, 0, -1):
        game = (latest - (k - 1)).clip(min=0)
        for stat, short_name in stats.items():
            values = games[stat].to_numpy()[game]
            columns[f'week_minus_{k}_{short_name}'] = np.where(so_far >= k, values, np.nan)

    print(f"Created {len(rows)} samples ({no_history.sum()} rows had no earlier game)")
    rows = rows.drop(columns=['when', 'game', 'so_far'])
    return pd.concat([rows, pd.DataFrame(columns)], axis=1)

def build_rows(games, sources, position, upcoming=None):
    """Every model input for every game, plus rows for upcoming player-weeks"""
    from workload import add_workload, players_without_a_game

    rosters = sources["rosters"]
    sources = {**sources, "rosters": rosters.assign(at_position=rosters["position"] == position)}
    extra = players_without_a_game(games, sources)
    if upcoming is not None:
        extra = pd.concat([upcoming, extra]).drop_duplicates(['player_id', 'season', 'week'])
    rows = add_context(create_sequences(games, extra, position), games, sources)
    return add_workload(rows, games, sources, position)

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
    
    print(f"\nTop 10 players by sample count:")
    print(sequences_df['player_name'].value_counts().head(10))

def main():
    """Download everything, then write each position's train/validation/test files"""
    weekly_data = load_raw_data()
    sources = load_context_sources(YEARS)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for position in POSITIONS:
        print("\n" + "=" * 50 + f"\n{position}\n" + "=" * 50)
        games = add_snap_share(filter_and_clean(weekly_data, position), sources["snaps"])
        rows = build_rows(games, sources, position)

        # Keep games that were played, in the seasons we train and score on
        keep = rows['target_points'].notna() & (rows['season'] > FIRST_SEASON)
        sequences_df = rows[keep].reset_index(drop=True)
        get_basic_stats(sequences_df)

        splits = create_train_val_test_split(sequences_df)
        for name, split in zip(["train", "val", "test"], splits):
            split.to_csv(DATA_DIR / f"{position.lower()}_{name}.csv", index=False)

    print(f"\n✓ Data pipeline complete. Files saved in {DATA_DIR}")

if __name__ == "__main__":
    main()

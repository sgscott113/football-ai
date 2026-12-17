"""
Backward-compatible config wrapper.
Legacy: Direct feature columns for RB (deprecated)
New: Use position_config.py for multi-position support
"""

from pathlib import Path

from position_config import get_position_config

# All generated files live under data/ in the repo, wherever scripts are run from
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
PREDICTIONS_DIR = DATA_DIR / "predictions"
# Kept in git, unlike data/: saved predictions can't be recreated honestly later
TRACK_RECORD_DIR = DATA_DIR.parent / "track_record"
MODEL_PATH = DATA_DIR / "best_model.pth"
PLAYER_PLOT_DIR = DATA_DIR / "plots" / "players"
LEAGUE_PLOT_DIR = DATA_DIR / "plots" / "league"

# Season splits. Make every modelling decision on VAL_SEASON; score TEST_SEASON
# only once v1 is finished, so it stays an honest estimate.
# 2013 is the earliest start: nflverse has no snap counts before it.
TRAIN_SEASONS = list(range(2013, 2024))
VAL_SEASON = 2024
TEST_SEASON = 2025

target_column = "target_points"

# Stats for each of the player's previous games
SEQUENCE_LENGTH = 8
SEQUENCE_FEATURES = [
    "carries", "rush_yds", "rush_tds", "targets", "rec_yds", "rec_tds", "points", "snap_pct",
]

# What's known about the upcoming game; see features.py
CONTEXT_FEATURES = [
    "opp_points_allowed", "implied_total", "spread", "is_home",
    "teammate_touches_out", "teammate_touches_back", "weeks_missed", "changed_team", "games_this_season",
]

# Oldest game first
sequence_columns = [
    f"week_minus_{k}_{feature}"
    for k in range(SEQUENCE_LENGTH, 0, -1)
    for feature in SEQUENCE_FEATURES
]
feature_columns = sequence_columns + CONTEXT_FEATURES

# New: Multi-position support (step 1.1)
def get_config_for_position(position: str):
    """
    Get position-specific configuration
    
    Args:
        position: 'QB', 'RB', 'WR', 'TE', or 'DEF'
        
    Returns:
        PositionConfig object with position-specific settings
    """
    return get_position_config(position)

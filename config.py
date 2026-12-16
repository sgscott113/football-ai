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
MODEL_PATH = DATA_DIR / "best_model.pth"
PLAYER_PLOT_DIR = DATA_DIR / "plots" / "players"
LEAGUE_PLOT_DIR = DATA_DIR / "plots" / "league"

# Season splits. Make every modelling decision on VAL_SEASON; score TEST_SEASON
# only once v1 is finished, so it stays an honest estimate.
# 2009 is the earliest start: nflverse has no targets for 2003-2008.
TRAIN_SEASONS = list(range(2009, 2024))
VAL_SEASON = 2024
TEST_SEASON = 2025

# Legacy RB-specific configuration (kept for backward compatibility)
target_column = "target_points"

feature_columns = [
    "week_minus_8_carries", "week_minus_8_rush_yds", "week_minus_8_rush_tds",
    "week_minus_8_targets", "week_minus_8_rec_yds", "week_minus_8_rec_tds",
    "week_minus_8_points",

    "week_minus_7_carries", "week_minus_7_rush_yds", "week_minus_7_rush_tds",
    "week_minus_7_targets", "week_minus_7_rec_yds", "week_minus_7_rec_tds",
    "week_minus_7_points",

    "week_minus_6_carries", "week_minus_6_rush_yds", "week_minus_6_rush_tds",
    "week_minus_6_targets", "week_minus_6_rec_yds", "week_minus_6_rec_tds",
    "week_minus_6_points",

    "week_minus_5_carries", "week_minus_5_rush_yds", "week_minus_5_rush_tds",
    "week_minus_5_targets", "week_minus_5_rec_yds", "week_minus_5_rec_tds",
    "week_minus_5_points",

    "week_minus_4_carries", "week_minus_4_rush_yds", "week_minus_4_rush_tds",
    "week_minus_4_targets", "week_minus_4_rec_yds", "week_minus_4_rec_tds",
    "week_minus_4_points",

    "week_minus_3_carries", "week_minus_3_rush_yds", "week_minus_3_rush_tds",
    "week_minus_3_targets", "week_minus_3_rec_yds", "week_minus_3_rec_tds",
    "week_minus_3_points",

    "week_minus_2_carries", "week_minus_2_rush_yds", "week_minus_2_rush_tds",
    "week_minus_2_targets", "week_minus_2_rec_yds", "week_minus_2_rec_tds",
    "week_minus_2_points",

    "week_minus_1_carries", "week_minus_1_rush_yds", "week_minus_1_rush_tds",
    "week_minus_1_targets", "week_minus_1_rec_yds", "week_minus_1_rec_tds",
    "week_minus_1_points"
]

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

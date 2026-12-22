"""Paths, season splits, positions and model inputs."""

from pathlib import Path

# All generated files live under data/ in the repo, wherever scripts are run from
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
PREDICTIONS_DIR = DATA_DIR / "predictions"
# Kept in git, unlike data/: saved predictions can't be recreated honestly later
TRACK_RECORD_DIR = DATA_DIR.parent / "track_record"
MODEL_PATH = DATA_DIR / "best_model.pth"
PLAYER_PLOT_DIR = DATA_DIR / "plots" / "players"
LEAGUE_PLOT_DIR = DATA_DIR / "plots" / "league"

# regular_touches: touches a game that make someone a real lineup option. A touch is a
#   carry or target, or for quarterbacks a dropback (pass attempt or sack) or carry
# pool: how many players a week are plausible starts, for judging start/sit calls
# top: list lengths for judging who we'd actually start
POSITIONS = {
    "RB": {"regular_touches": 8, "pool": 36, "top": (12, 24)},
    "WR": {"regular_touches": 5, "pool": 48, "top": (12, 36)},
    "TE": {"regular_touches": 4, "pool": 18, "top": (6, 12)},
    "QB": {"regular_touches": 20, "pool": 18, "top": (6, 12)},
}

# Season splits. Make every modelling decision on VAL_SEASON; score TEST_SEASON
# only once v1 is finished, so it stays an honest estimate.
# 2013 is the earliest usable season: nflverse has no snap counts before it. It only
# teaches the workload models, which need an earlier season to learn from.
FIRST_SEASON = 2013
TRAIN_SEASONS = list(range(2014, 2024))
VAL_SEASON = 2024
TEST_SEASON = 2025

target_column = "target_points"

# Stats for each of the player's previous games
SEQUENCE_LENGTH = 8
SEQUENCE_FEATURES = [
    "carries", "rush_yds", "rush_tds", "targets", "rec_yds", "rec_tds", "points", "snap_pct",
]
QB_SEQUENCE_FEATURES = [
    "carries", "rush_yds", "rush_tds", "points", "snap_pct",
    "attempts", "pass_yds", "pass_tds", "ints", "sacks",
]


def sequence_features(position):
    return QB_SEQUENCE_FEATURES if position == "QB" else SEQUENCE_FEATURES

# Who the player is beyond his last few games; see add_profile in features.py
PROFILE_FEATURES = [
    "points_last_16", "points_last_32", "points_long_run",
    "touches_last_16", "touches_last_32", "touches_long_run",
    "best_stretch", "draft_pick", "years_played", "years_played_squared", "draft_pick_if_young",
]

# What's known about the upcoming game; see features.py
GAME_FEATURES = PROFILE_FEATURES + [
    "opp_points_allowed", "implied_total", "spread", "is_home",
    "teammate_touches_out", "teammate_touches_back", "weeks_missed", "changed_team", "games_this_season",
]

# The player's expected work and his backfield's; see workload.py
WORKLOAD_FEATURES = [
    "solo_touches", "expected_touches", "team_touches_expected", "rival_touches_expected",
]
CONTEXT_FEATURES = GAME_FEATURES + WORKLOAD_FEATURES



def columns_for(features):
    """Sequence columns for these per-game stats, oldest game first"""
    return [f"week_minus_{k}_{f}" for k in range(SEQUENCE_LENGTH, 0, -1) for f in features]


def sequence_features_in(df):
    """The per-game stats a position's rows were built with (see sequence_features)"""
    return QB_SEQUENCE_FEATURES if "week_minus_1_pass_yds" in df.columns else SEQUENCE_FEATURES


def sequence_columns_in(df):
    return columns_for(sequence_features_in(df))


def feature_columns_in(df):
    return sequence_columns_in(df) + CONTEXT_FEATURES


# Running backs, receivers and tight ends
sequence_columns = columns_for(SEQUENCE_FEATURES)
feature_columns = sequence_columns + CONTEXT_FEATURES
# Columns that count a player's touches, for any position
TOUCH_COLUMN_ENDINGS = ("_carries", "_targets", "_attempts", "_sacks")

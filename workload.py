"""
Expected touches that add up across each team's players at a position.

A touch is a carry or target, or for quarterbacks a dropback or carry. For
quarterbacks this is mostly a guess at who starts.

Judged one at a time, a team's backs can be promised more work than the team has to
give. Here each back's own estimate is scaled so the backfield matches the touches
his team is expected to have. Backs who might not play count in proportion to their
chance of playing.

Each season's estimates come from models fitted on earlier seasons only.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import with_gaps_filled
from config import GAME_FEATURES, TOUCH_COLUMN_ENDINGS, sequence_columns_in
from features import listed_players, team_games, touches_of

TEAM_WINDOWS = [4, 8, 16]
TEAM_INPUTS = [f"team_touches_last_{n}" for n in TEAM_WINDOWS] + [
    "implied_total", "spread", "is_home", "opp_points_allowed",
]
# Keeps one odd backfield from producing an extreme adjustment
SCALE_LIMITS = (0.4, 2.5)


def scaled_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 9)))


def scaled_logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=500))


def players_without_a_game(games, sources):
    """Available backs with no stats that week, because they sat out or it hasn't been played"""
    available = listed_players(sources["injuries"], sources["rosters"])
    slate = team_games(sources["schedule"])[["season", "week", "team", "opponent"]]
    available = available.merge(slate, on=["season", "week", "team"])
    played = games[["player_id", "season", "week"]].assign(played=True)
    available = available.merge(played, on=["player_id", "season", "week"], how="left")
    return available[available["played"].isna()].drop(columns="played")


def team_touch_history(games, schedule_teams):
    """Touches by each team's backs, with averages over its previous games"""
    touches = games.assign(team_touches=touches_of(games))
    touches = touches.groupby(["season", "week", "recent_team"])["team_touches"].sum()
    touches = touches.rename_axis(["season", "week", "team"]).reset_index()
    teams = schedule_teams[["season", "week", "team"]].merge(touches, how="left")
    teams = teams.sort_values(["team", "season", "week"])
    by_team = teams.groupby("team")["team_touches"]
    for n in TEAM_WINDOWS:
        teams[f"team_touches_last_{n}"] = by_team.transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean()
        )
    return teams.rename(columns={"week": "target_week"})


def add_workload(rows, games, sources):
    """
    Add every WORKLOAD_FEATURES column.

    rows must hold every available back, not only those who played. Otherwise the
    totals would give away who turned out to be inactive.
    """
    size, keys = len(rows), ["season", "target_week", "team"]
    listed = listed_players(sources["injuries"], sources["rosters"]).rename(columns={"week": "target_week"})
    rows = rows.merge(listed.assign(listed=True), on=["player_id", *keys], how="left")
    rows["listed"] = rows["listed"].notna()
    teams = team_touch_history(games, team_games(sources["schedule"]))
    rows = rows.merge(teams, on=keys, how="left").reset_index(drop=True)

    actual = games.assign(touches=touches_of(games), target_week=games["week"])
    rows = rows.merge(
        actual[["player_id", "season", "target_week", "touches"]],
        on=["player_id", "season", "target_week"], how="left",
    )
    if len(rows) != size:
        raise ValueError("Adding workload changed the number of rows")

    inputs = with_gaps_filled(rows, sequence_columns_in(rows) + GAME_FEATURES)
    availability = inputs.assign(questionable=rows["questionable"], games_available=rows["games_available"])
    played = rows["touches"].notna()
    team_rows = rows[played].drop_duplicates(keys).dropna(subset=TEAM_INPUTS)

    recent = [c for c in sequence_columns_in(rows) if c.endswith(TOUCH_COLUMN_ENDINGS)]
    # Without an earlier season to learn from, fall back on simple averages
    expected = (rows[recent].sum(axis=1) / rows["games_available"]).astype(float)
    chance = pd.Series(1.0, index=rows.index)
    team_total = rows["team_touches_last_8"].fillna(expected.groupby([rows[k] for k in keys]).transform("sum"))

    for season in sorted(rows["season"].unique()):
        now, before = rows["season"] == season, rows["season"] < season
        if not (before & played).any():
            continue
        fit = before & played
        expected[now] = scaled_ridge().fit(inputs[fit], rows.loc[fit, "touches"]).predict(inputs[now])
        fit = before & rows["listed"]
        if played[fit].nunique() == 2:
            chance[now] = scaled_logistic().fit(availability[fit], played[fit]).predict_proba(availability[now])[:, 1]
        past = team_rows[team_rows["season"] < season]
        team_total[now] = scaled_ridge().fit(past[TEAM_INPUTS], past["team_touches"]).predict(
            rows.loc[now, TEAM_INPUTS].fillna(past[TEAM_INPUTS].mean())
        )

    expected = expected.clip(lower=0.2)
    share = expected * chance.where(rows["listed"], 0.0)
    rivals = share.groupby([rows[k] for k in keys]).transform("sum") - share
    scale = (team_total / (expected + rivals)).clip(*SCALE_LIMITS)
    rows["solo_touches"] = expected
    rows["expected_touches"] = expected * scale
    rows["team_touches_expected"] = team_total
    rows["rival_touches_expected"] = rivals
    return rows.drop(columns=["listed", "touches", "team_touches", *[f"team_touches_last_{n}" for n in TEAM_WINDOWS]])

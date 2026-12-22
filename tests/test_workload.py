import pandas as pd
import pytest

from config import CONTEXT_FEATURES
from data_load import build_rows, filter_and_clean
from features import add_snap_share
from test_predict import inputs


def build(change=None):
    raw, sources = inputs()
    # Two IND backs averaging 2 touches each: A, and B who is ruled out for week 11
    sources["rosters"] = pd.concat([
        pd.DataFrame({"gsis_id": ["A", "B"], "team": "IND", "status": "ACT", "season": 2021,
                      "week": w, "position": "RB", "draft_number": 10, "years_exp": 1, "full_name": ["A", "B"]})
        for w in range(1, 12)
    ])
    if change:
        raw = change(raw, sources)
    games = add_snap_share(filter_and_clean(raw, "RB"), sources["snaps"])
    return build_rows(games, sources, "RB").set_index(["player_id", "target_week"])


def test_a_backfield_adds_up_to_the_teams_expected_touches():
    week = build().xs(10, level="target_week")
    assert week.expected_touches.sum() == pytest.approx(week.team_touches_expected.iloc[0])


def test_a_ruled_out_back_is_not_a_rival():
    rows = build()
    assert rows.loc[("A", 10), "rival_touches_expected"] == 2.0
    assert rows.loc[("A", 11), "rival_touches_expected"] == 0.0
    assert rows.loc[("A", 11), "expected_touches"] > rows.loc[("A", 10), "expected_touches"]


def test_sitting_out_by_surprise_does_not_change_a_teammates_inputs():
    def b_sits_out_week_10(raw, sources):
        return raw[~((raw.player_id == "B") & (raw.week == 10))]

    normal, surprise = build(), build(b_sits_out_week_10)
    assert pd.isna(surprise.loc[("B", 10), "target_points"])
    pd.testing.assert_series_equal(
        normal.loc[("A", 10), CONTEXT_FEATURES], surprise.loc[("A", 10), CONTEXT_FEATURES]
    )


def test_long_run_averages_use_only_earlier_games():
    rows = build()
    # A scores 1, 2, 3... so before week 4 the average is 2, and before week 10 it's 5
    assert rows.loc[("A", 4), "points_last_16"] == 2.0
    assert rows.loc[("A", 10), "points_last_16"] == 5.0
    assert rows.loc[("A", 10), "best_stretch"] == 5.5  # weeks 2-9


def test_recent_shares_count_missed_team_games_as_zero():
    from workload import recent_shares

    games = pd.DataFrame({
        "player_id": ["Q1", "Q1", "Q2", "Q2"], "season": 2021, "week": [1, 2, 2, 3],
        "recent_team": "NE", "touches": [30.0, 20.0, 10.0, 40.0],
    })
    schedule_teams = pd.DataFrame({"season": 2021, "week": [1, 2, 3, 4], "team": "NE"})
    rows = pd.DataFrame({"player_id": ["Q1", "Q2"], "season": 2021, "target_week": 4, "team": "NE"})
    now, last, last_3 = recent_shares(rows, games, schedule_teams)
    assert now.tolist() == [0.0, 0.0]          # week 4 hasn't been played
    assert last.tolist() == [0.0, 1.0]         # Q1 missed week 3
    assert last_3 == pytest.approx([(0 + 2 / 3 + 1) / 3, (1 + 1 / 3 + 0) / 3])

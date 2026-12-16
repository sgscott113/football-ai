import pandas as pd
import pytest

import predict
from test_sequences import make_games

SCHEDULE = pd.DataFrame(
    [(2021, w, f"2021-09-{w:02d}", "IND", "DAL", 20.0 if w < 11 else None) for w in range(1, 13)],
    columns=["season", "week", "gameday", "home_team", "away_team", "home_score"],
)


def inputs():
    raw = pd.concat([
        make_games("A", 2021, range(1, 11), 1),
        make_games("B", 2021, range(1, 11), 5),
        make_games("B", 2021, range(1, 11), 5).assign(player_id="D", position="QB", team="DAL"),
    ])
    rosters = pd.DataFrame(
        [("A", "IND", "ACT"), ("B", "DAL", "ACT"), ("C", "IND", "RES"), ("N", "IND", "ACT")],
        columns=["gsis_id", "team", "status"],
    ).assign(week=11, position="RB", full_name=lambda d: d["gsis_id"])
    injuries = pd.DataFrame({"week": [11], "gsis_id": ["B"], "report_status": ["Out"]})
    return raw, SCHEDULE, rosters, injuries


def test_next_week_is_the_first_unplayed_one():
    assert predict.next_week(SCHEDULE, "2021-09-11") == (2021, 11)


def test_predictions_use_current_team_and_put_out_players_last():
    result = predict.predict_week(*inputs(), 2021, 11)
    # C is on reserve and N has no past games
    assert result.player_id.tolist() == ["A", "B"]
    b = result.iloc[1]
    assert (b.team, b.opponent, b.venue, b.injury_status) == ("DAL", "IND", "away", "Out")
    assert pd.isna(b["rank"])
    assert result.avg_last_8.tolist() == [6.5, 10.5]


def test_later_games_never_change_a_prediction():
    raw, schedule, rosters, injuries = inputs()
    rest = schedule, rosters.assign(week=9), injuries
    before = predict.predict_week(raw, *rest, 2021, 9)
    raw.loc[raw.week >= 9, "fantasy_points_ppr"] = 99.0
    pd.testing.assert_frame_equal(before, predict.predict_week(raw, *rest, 2021, 9))


def test_incomplete_stats_stop_the_run():
    raw, *rest = inputs()
    with pytest.raises(SystemExit, match="aren't complete"):
        predict.predict_week(raw[raw.week < 10], *rest, 2021, 11)

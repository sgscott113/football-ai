import pandas as pd
import pytest

import predict
from features import points_allowed, team_games
from test_sequences import make_games

# IND hosts DAL every week and is favored by 3 with a total of 47; weeks 11-12 are unplayed
SCHEDULE = pd.DataFrame([
    {"season": 2021, "week": w, "gameday": f"2021-09-{w:02d}", "home_team": "IND",
     "away_team": "DAL", "home_score": 20.0 if w < 11 else None, "spread_line": 3.0, "total_line": 47.0}
    for w in range(1, 13)
])


def inputs(week=11):
    a = make_games("A", 2021, range(1, 11), 1)
    b = make_games("B", 2021, range(1, 11), 5)
    defense = make_games("D", 2021, range(1, 11), 5).assign(position="QB", team="DAL")
    # Snap share comes from its own file
    raw = pd.concat([a, b, defense]).drop(columns="offense_pct")
    snaps = raw[["player_id", "season", "week", "team"]].assign(offense_pct=0.5)
    rosters = pd.DataFrame(
        [("A", "IND", "ACT"), ("B", "DAL", "ACT"), ("C", "IND", "RES"), ("N", "IND", "ACT")],
        columns=["gsis_id", "team", "status"],
    ).assign(season=2021, week=week, position="RB", draft_number=10, years_exp=1, full_name=lambda d: d["gsis_id"])
    injuries = pd.DataFrame(
        {"season": [2021], "week": [week], "gsis_id": ["B"], "team": ["DAL"], "report_status": ["Doubtful"]}
    )
    sources = {"schedule": SCHEDULE, "snaps": snaps, "rosters": rosters, "injuries": injuries}
    return raw, sources


def run(raw, sources, week):
    return predict.predict_week(raw, sources, 2021, week, model="ridge")


def test_next_week_is_the_first_unplayed_one():
    assert predict.next_week(SCHEDULE, "2021-09-11") == (2021, 11)


def test_predictions_use_current_team_and_put_ruled_out_players_last():
    result = run(*inputs(), 11)
    # C is on reserve and N has no past games
    assert result.player_id.tolist() == ["A", "B"]
    b = result.iloc[1]
    assert (b.team, b.opponent, b.venue, b.injury_status) == ("DAL", "IND", "away", "Doubtful")
    assert pd.isna(b["rank"])
    assert result.avg_last_8.tolist() == [6.5, 10.5]


def test_absent_teammates_work_counts_for_the_team_he_played_on():
    raw, sources = inputs()
    result = run(raw, sources, 11).set_index("player_id")
    # B played for IND until last week: 1 carry + 1 target a game. His own absence isn't his gain.
    assert result.teammate_touches_out.to_dict() == {"A": 2.0, "B": 0.0}


def test_returning_teammate_counts_by_the_share_of_games_he_missed():
    raw, sources = inputs()
    # C averaged 2 touches for IND in weeks 1-4, then missed 6 of the last 8 games
    c = make_games("C", 2021, range(1, 5), 1)
    raw = pd.concat([raw, c.drop(columns="offense_pct")])
    on_reserve = run(raw, sources, 11).set_index("player_id")
    assert on_reserve.teammate_touches_back["A"] == 0

    sources["rosters"].loc[sources["rosters"].gsis_id == "C", "status"] = "ACT"
    back = run(raw, sources, 11).set_index("player_id")
    assert back.teammate_touches_back["A"] == 1.5
    assert back.teammate_touches_back["C"] == 0

    # Week 11 hasn't been played, so it isn't a game he missed
    sources["rosters"]["week"] = sources["injuries"]["week"] = 12
    later = run(raw, sources, 12).set_index("player_id")
    assert later.teammate_touches_back["A"] == 1.5


def test_later_games_never_change_a_prediction():
    raw, sources = inputs(week=9)
    before = run(raw, sources, 9)
    raw.loc[raw.week >= 9, ["fantasy_points_ppr", "carries"]] = 99.0
    sources["snaps"].loc[sources["snaps"].week >= 9, "offense_pct"] = 0.0
    pd.testing.assert_frame_equal(before, run(raw, sources, 9))


def test_incomplete_stats_or_snaps_stop_the_run():
    raw, sources = inputs()
    with pytest.raises(SystemExit, match="stats aren't complete"):
        run(raw[raw.week < 10], sources, 11)
    sources["snaps"] = sources["snaps"][sources["snaps"].week < 10]
    with pytest.raises(SystemExit, match="snap counts aren't complete"):
        run(raw, sources, 11)


def test_betting_lines_are_from_each_teams_side():
    lines = team_games(SCHEDULE).query("week == 1").set_index("team")
    assert lines.implied_total.to_dict() == {"IND": 25.0, "DAL": 22.0}
    assert lines.spread.to_dict() == {"IND": 3.0, "DAL": -3.0}


def test_points_allowed_uses_only_earlier_games():
    games = make_games("A", 2021, range(1, 11), 1).rename(columns={"team": "recent_team"})
    allowed = points_allowed(games, team_games(SCHEDULE)).query("opponent == 'DAL'")
    allowed = allowed.set_index("week").opp_points_allowed
    assert pd.isna(allowed[1])
    assert allowed[3] == 1.5
    assert allowed[11] == 6.5  # weeks 3-10


def test_unclear_starters_lists_teams_without_a_clear_quarterback():
    result = pd.DataFrame({
        "rank": [1, 2, 3, 4, pd.NA],
        "player_name": ["A", "B", "C", "D", "E"],
        "team": ["NE", "NE", "BUF", "BUF", "BUF"],
        "expected_touches": [15.0, 13.0, 38.0, 2.0, 30.0],  # E is ruled out, so he doesn't count
    })
    assert predict.unclear_starters(result) == ["NE: A 54%, B 46%"]

from datetime import datetime, timezone

import pandas as pd

import tracker

SCHEDULE = pd.DataFrame({
    "season": 2021, "week": 3, "game_type": "REG",
    "gameday": ["2021-09-23", "2021-09-26"], "gametime": ["20:20", "13:00"],
    "home_team": ["A", "C"], "away_team": ["B", "OAK"], "home_score": [20.0, None],
})


def result(points):
    return pd.DataFrame({
        "player_id": ["p1", "p2"], "player_name": ["p1", "p2"], "team": ["A", "LV"],
        "opponent": ["B", "C"], "predicted_points": points, "injury_status": "",
    })


def at(day, hour):
    return datetime(2021, 9, day, hour, tzinfo=timezone.utc)


def test_kickoffs_are_converted_from_eastern_and_use_current_team_codes():
    times = tracker.kickoffs(SCHEDULE).set_index("team").kickoff
    assert times["A"] == pd.Timestamp("2021-09-24 00:20", tz="UTC")
    assert times["LV"] == pd.Timestamp("2021-09-26 17:00", tz="UTC")


def test_the_last_save_before_each_kickoff_counts(tmp_path):
    for now, points in [(at(22, 12), [1.0, 1.0]), (at(25, 12), [2.0, 2.0]), (at(26, 18), [3.0, 3.0])]:
        path = tracker.save_predictions(result(points), SCHEDULE, "RB", 2021, 3, now=now, folder=tmp_path)
    assert path is None  # every game had started by the last save
    saved = tracker.load_saved(tmp_path).set_index("player_id").predicted_points
    assert saved.to_dict() == {"p1": 1.0, "p2": 2.0}


def test_a_week_is_final_only_with_every_score_and_stat():
    stats = pd.DataFrame({"season": 2021, "week": 3, "team": ["A", "B", "C", "LV"]})
    done = SCHEDULE.assign(home_score=20.0)
    assert not tracker.week_is_final(SCHEDULE, stats, 2021, 3)
    assert not tracker.week_is_final(done, stats[stats.team != "LV"], 2021, 3)
    assert tracker.week_is_final(done, stats, 2021, 3)


def test_disagreements_go_to_whoever_was_closer():
    n = 20
    week = pd.DataFrame({"target_points": [float(n - i) for i in range(n)]})
    week["expert_rank"] = range(1, n + 1)
    week["predicted_points"] = week["target_points"]
    week.loc[0, "predicted_points"] = 0.0  # the top scorer, whom we had last
    scores, apart = tracker.score_week(week, "RB")
    assert scores["experts"]["start_sit_right"] == 1.0
    assert scores["ours"]["start_sit_right"] < 1.0
    assert apart["closer"].tolist() == ["experts"]

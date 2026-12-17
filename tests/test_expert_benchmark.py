import numpy as np
import pandas as pd

from expert_benchmark import attach_rankings, week_scores


def test_only_rankings_captured_before_a_game_are_used():
    day = pd.Timestamp
    rows = pd.DataFrame({
        "player_id": ["thu", "sun", "sun2"], "team": ["A", "B", "C"], "season": 2021, "target_week": 3,
    })
    dates = pd.DataFrame({
        "team": ["A", "B", "C"], "season": 2021, "target_week": 3,
        "gameday": [day("2021-09-23"), day("2021-09-26"), day("2021-09-26")],
    })
    rankings = pd.DataFrame(
        [("sun", day("2021-09-17"), 9.0), ("sun", day("2021-09-24"), 2.0),
         ("thu", day("2021-09-24"), 1.0), ("sun", day("2021-09-26"), 5.0)],
        columns=["player_id", "scrape_date", "expert_rank"],
    )
    result = attach_rankings(rows, rankings, dates).set_index("player_id").expert_rank
    # Thursday's game is gone, Friday's ranking is used, and unranked players stay blank
    assert result["sun"] == 2.0
    assert list(result.index) == ["sun", "sun2"] and np.isnan(result["sun2"])


def test_start_sit_score_counts_correctly_ordered_candidate_pairs():
    week = pd.DataFrame({"target_points": [20.0, 10.0, 5.0, 99.0], "candidate": [True, True, True, False]})
    assert week_scores(week, np.array([3.0, 2.0, 1.0, 0.0]))["start_sit_right"] == 1.0
    assert week_scores(week, np.array([2.0, 3.0, 1.0, 0.0]))["start_sit_right"] == 2 / 3

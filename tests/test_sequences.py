"""Run from the repository root: python -m pytest"""

import numpy as np
import pandas as pd
import pytest
import torch

from baseline import BASELINES
from config import CONTEXT_FEATURES, QB_SEQUENCE_FEATURES, SEQUENCE_FEATURES, feature_columns, sequence_features_in
from data_load import SEQUENCE_STATS, create_sequences, filter_and_clean
from dataset import RBSequenceDataset
from model import RBTransformerModel


def make_games(player, season, weeks, first_points):
    return pd.DataFrame([
        {
            "player_id": player, "player_name": player, "position": "RB",
            "season": season, "season_type": "REG", "week": week,
            "opponent_team": "DAL", "team": "IND", "receptions": 0,
            **{stat: 1.0 for stat in SEQUENCE_STATS},
            "fantasy_points_ppr": float(first_points + i),
        }
        for i, week in enumerate(weeks)
    ])


@pytest.fixture
def sequences():
    raw = pd.concat([
        make_games("B", 2021, [1, 2], 100),
        make_games("A", 2022, range(1, 5), 11),   # later season first: order must not matter
        make_games("A", 2021, range(1, 11), 1),
    ])
    rows = create_sequences(filter_and_clean(raw, "RB"))
    return rows.assign(**{name: 1.0 for name in CONTEXT_FEATURES})


def row(df, player, season, week):
    match = df[(df.player_id == player) & (df.season == season) & (df.target_week == week)]
    assert len(match) == 1
    return match.iloc[0]


def history(r):
    return [r[f"week_minus_{k}_points"] for k in range(8, 0, -1)]


def test_history_crosses_seasons_and_excludes_the_target(sequences):
    r = row(sequences, "A", 2022, 1)
    assert r.target_points == 11
    assert history(r) == [3, 4, 5, 6, 7, 8, 9, 10]


def test_short_history_is_padded_on_the_old_side(sequences):
    r = row(sequences, "A", 2021, 3)
    assert r.games_available == 2
    assert np.isnan(history(r)[:6]).all()
    assert history(r)[6:] == [1, 2]


def test_players_do_not_share_history_and_first_games_are_dropped(sequences):
    b = sequences[sequences.player_id == "B"]
    assert b.target_week.tolist() == [2]
    assert history(b.iloc[0])[-1] == 100


def test_playoffs_and_other_positions_are_removed():
    raw = make_games("A", 2021, [18, 19], 1)
    raw.loc[1, "season_type"] = "POST"
    other = make_games("Q", 2021, [1], 1).assign(position="QB")
    clean = filter_and_clean(pd.concat([raw, other]), "RB")
    assert clean.week.tolist() == [18]


def test_padding_does_not_affect_the_transformer(sequences):
    data = RBSequenceDataset(sequences)
    batch = {k: v.clone() for k, v in data[:].items()}
    assert batch["seq_mask"].sum(dim=1).tolist() == sequences.games_available.tolist()

    torch.manual_seed(0)
    model = RBTransformerModel(len(SEQUENCE_FEATURES), len(CONTEXT_FEATURES)).eval()
    with torch.no_grad():
        before = model(batch["seq_feats"], batch["seq_mask"], batch["context_feats"])
        batch["seq_feats"][~batch["seq_mask"]] = 999.0
        after = model(batch["seq_feats"], batch["seq_mask"], batch["context_feats"])
    assert torch.isfinite(before).all()
    assert torch.allclose(before, after, atol=1e-5)


def test_baselines_handle_short_history(sequences):
    assert sequences[feature_columns].isna().any().any()
    for fit in BASELINES.values():
        assert np.isfinite(fit(sequences)(sequences)).all()
    last8 = BASELINES["Average of last 8"](sequences)(sequences)
    i = sequences.index.get_loc(row(sequences, "A", 2021, 3).name)
    assert last8[i] == 1.5


def test_quarterbacks_get_passing_history_and_count_dropbacks():
    raw = pd.concat([make_games("Q", 2021, range(1, 6), 10).assign(position="QB")])
    games = filter_and_clean(raw, "QB")
    # One attempt, one sack and one carry a game
    assert games.touches.tolist() == [3.0] * 5
    rows = create_sequences(games, position="QB").assign(**{name: 1.0 for name in CONTEXT_FEATURES})
    assert "week_minus_1_pass_yds" in rows and "week_minus_1_targets" not in rows
    assert sequence_features_in(rows) == QB_SEQUENCE_FEATURES
    assert RBSequenceDataset(rows)[:]["seq_feats"].shape == (4, 8, len(QB_SEQUENCE_FEATURES))
    for fit in BASELINES.values():
        assert np.isfinite(fit(rows)(rows)).all()

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd


class RBSequenceDataset(Dataset):
    """
    Dataset for RB fantasy prediction using sequences of up to 8 games.
    Expects a DataFrame with flattened columns like:
        week_minus_8_carries, week_minus_8_rush_yds, ...
        week_minus_1_points
    Games a player doesn't have yet are NaN; they are zeroed and masked out.
    plus:
        target_points (regression target)
        tier (classification target)
        opponent, team (context features)
    """

    def __init__(self, df: pd.DataFrame, sequence_length: int = 8):
        self.df = df.copy().reset_index(drop=True)
        self.sequence_length = sequence_length

        # Per-game features in each time step
        self.feature_names = [
            "carries",
            "rush_yds",
            "rush_tds",
            "targets",
            "rec_yds",
            "rec_tds",
            "points",
        ]

        # Build list of column groups for each time step
        # Example: week_minus_8_carries, week_minus_8_rush_yds, ...
        self.week_columns = []
        for t in range(sequence_length, 0, -1):
            cols = [f"week_minus_{t}_{feat}" for feat in self.feature_names]
            self.week_columns.append(cols)

        # Context features (expand later as needed)
        self.context_cols = ["opponent", "team"]

        # Convert categorical context to numeric codes PERMANENTLY
        for col in self.context_cols:
            if col in self.df.columns:
                # First fill NaN with a default value
                self.df[col] = self.df[col].fillna("UNKNOWN")
                # Then convert to category codes
                cat_dtype = pd.CategoricalDtype(categories=sorted(self.df[col].unique()))
                self.df[col] = self.df[col].astype(cat_dtype).cat.codes.astype(np.float32)

        # Build every tensor once up front: rows are [N, T, F]
        seq = np.stack(
            [self.df[cols].to_numpy(dtype=np.float32) for cols in self.week_columns], axis=1
        )
        mask = ~np.isnan(seq).any(axis=2)  # True = real game
        if not mask.any(axis=1).all():
            raise ValueError("Every row needs at least one previous game")

        points = self.df["target_points"].to_numpy(dtype=np.float32)
        self.tensors = {
            "seq_feats": torch.from_numpy(np.where(mask[..., None], seq, 0.0).astype(np.float32)),
            "seq_mask": torch.from_numpy(mask),
            "context_feats": torch.from_numpy(
                self.df[self.context_cols].to_numpy(dtype=np.float32, copy=True)
            ),
            "y_reg": torch.from_numpy(points.copy()),
            "y_cls": torch.from_numpy((points >= 10).astype(np.float32)),
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return {name: values[idx] for name, values in self.tensors.items()}

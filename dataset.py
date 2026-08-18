import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd


class RBSequenceDataset(Dataset):
    """
    Dataset for RB fantasy prediction using 8-game sequences.
    Expects a DataFrame with flattened columns like:
        week_minus_8_carries, week_minus_8_rush_yds, ...
        week_minus_1_points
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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Build sequence tensor [T=8, F]
        seq = []
        for cols in self.week_columns:
            seq.append(row[cols].values.astype(np.float32))
        seq = np.stack(seq, axis=0)  # shape [8, F]

        # Mask (all True because your ingestion pipeline never pads)
        mask = np.ones(self.sequence_length, dtype=bool)

        # Context features - already numeric
        context = row[self.context_cols].values.astype(np.float32)

        # Targets
        y_reg = np.float32(row["target_points"])
        y_cls = np.float32(1.0 if row["target_points"] >= 10 else 0.0)

        return {
            "seq_feats": torch.tensor(seq),          # [8, F]
            "seq_mask": torch.tensor(mask),          # [8]
            "context_feats": torch.tensor(context),  # [C]
            "y_reg": torch.tensor(y_reg),
            "y_cls": torch.tensor(y_cls),
        }

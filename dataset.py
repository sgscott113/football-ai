import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import CONTEXT_FEATURES, SEQUENCE_LENGTH, sequence_columns_in, sequence_features_in, target_column


class RBSequenceDataset(Dataset):
    """
    Each item has:
        seq_feats      [T, F]  previous games, oldest first
        seq_mask       [T]     True = real game, False = the player hadn't played that many
        context_feats  [C]     what's known about the upcoming game
        y_reg                  points scored (absent when df has no target column)
    """

    def __init__(self, df: pd.DataFrame):
        seq = df[sequence_columns_in(df)].to_numpy(dtype=np.float32)
        seq = seq.reshape(len(df), SEQUENCE_LENGTH, len(sequence_features_in(df)))
        mask = ~np.isnan(seq).any(axis=2)
        if not mask.any(axis=1).all():
            raise ValueError("Every row needs at least one previous game")

        self.tensors = {
            "seq_feats": torch.from_numpy(np.where(mask[..., None], seq, np.float32(0))),
            "seq_mask": torch.from_numpy(mask),
            "context_feats": torch.tensor(df[CONTEXT_FEATURES].to_numpy(dtype=np.float32)),
        }
        if target_column in df:
            self.tensors["y_reg"] = torch.tensor(df[target_column].to_numpy(dtype=np.float32))

    def __len__(self):
        return len(self.tensors["seq_mask"])

    def __getitem__(self, idx):
        return {name: values[idx] for name, values in self.tensors.items()}

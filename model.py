import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=64):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class RBTransformerModel(nn.Module):
    """
    Predicts fantasy points from a player's previous games and the upcoming matchup.

    Input scaling is stored with the weights, so a saved model always applies the
    scaling it was trained with. Call fit_scaling on the training data first.
    """

    def __init__(
        self,
        seq_feature_dim: int,
        context_dim: int,
        d_model: int = 32,
        n_heads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()

        for name, size in [("seq", seq_feature_dim), ("context", context_dim), ("target", 1)]:
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

        self.d_model = d_model

        # Project per-game features
        self.input_proj = nn.Linear(seq_feature_dim, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Project context features
        self.context_proj = nn.Linear(context_dim, d_model)

        # Combine sequence + context
        self.combined_proj = nn.Linear(d_model * 2, d_model)

        # Regression head
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def fit_scaling(self, dataset):
        """Set input and target scaling from the training data"""
        data = dataset.tensors
        for name, values in [
            ("seq", data["seq_feats"][data["seq_mask"]]),
            ("context", data["context_feats"]),
            ("target", data["y_reg"].unsqueeze(-1)),
        ]:
            getattr(self, f"{name}_mean").copy_(values.mean(dim=0))
            getattr(self, f"{name}_std").copy_(values.std(dim=0).clamp(min=1e-6))

    def forward(self, seq_feats, seq_mask, context_feats):
        seq_feats = (seq_feats - self.seq_mean) / self.seq_std
        context_feats = (context_feats - self.context_mean) / self.context_std

        # Project sequence features
        x = self.input_proj(seq_feats)
        x = self.pos_encoding(x)

        # Transformer expects True = PAD
        key_padding_mask = ~seq_mask

        # Encode sequence
        x = self.transformer_encoder(
            x, src_key_padding_mask=key_padding_mask
        )

        # Masked average pooling
        mask = seq_mask.unsqueeze(-1)
        x_masked = x * mask
        sum_x = x_masked.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        seq_repr = sum_x / lengths

        # Project context
        ctx_repr = self.context_proj(context_feats)

        # Combine
        combined = torch.cat([seq_repr, ctx_repr], dim=-1)
        combined = torch.relu(self.combined_proj(combined))

        scaled = self.reg_head(combined).squeeze(-1)
        return scaled * self.target_std + self.target_mean

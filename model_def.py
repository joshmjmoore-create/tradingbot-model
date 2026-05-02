import torch
import torch.nn as nn


class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        output_dim: int = 3,
        dropout: float = 0.1,
        seq_len: int = 400,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.seq_len = seq_len

        self.input_proj = nn.Linear(input_dim, d_model)

        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_dim) = (batch, 400, 6)
        x = self.input_proj(x)
        x = x + self.pos_emb[:, : x.size(1), :]

        enc = self.encoder(x)

        last_token = enc[:, -1, :]

        out = self.head(last_token)  # (B, 3)
        return out


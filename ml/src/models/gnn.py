"""The model, in plain PyTorch (no torch-geometric needed).

  1. GRU: reads the last 48 h of each city            -> one summary vector per city
  2. Graph attention: each city collects messages from the others. How much it listens
     depends on both summaries, the distance, and whether the wind blows from there to here
  3. Decoder: summary + lead time + target clock/season -> 4 class scores for each hour 1..48
"""
import torch
from torch import nn
from torch.nn import functional as F

import ml.src.config as C


class GraphAttention(nn.Module):
    def __init__(self, dim, edge_dim, heads=4):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.heads = heads
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.q_norm, self.k_norm = nn.RMSNorm(dim // heads), nn.RMSNorm(dim // heads)
        self.edge = nn.Linear(edge_dim, heads)
        self.out = nn.Linear(dim, dim)

        # "Listen to nobody" option, so a useless neighbour can be ignored.
        self.null = nn.Parameter(torch.zeros(heads))

    def forward(self, h, edge):
        B, N, D = h.shape
        q, k, v = (f(h).view(B, N, self.heads, -1) for f in (self.q, self.k, self.v))
        q, k, v = self.q_norm(q), self.k_norm(k), F.gelu(v)

        score = torch.einsum("bihd,bjhd->bhij", q, k) / q.shape[-1] ** 0.5
        score = score + self.edge(edge).permute(0, 3, 1, 2)
        score = score.masked_fill(torch.eye(N, dtype=torch.bool, device=h.device), float("-inf"))

        null = self.null.view(1, -1, 1, 1).expand(B, -1, N, 1)

        att = torch.cat([score, null], -1).softmax(-1)[..., :N]         # [B, heads, to, from]
        msg = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, N, D)
        
        return self.out(msg), att


class RainGNN(nn.Module):
    def __init__(self, 
            n_features, 
            n_cities, 
            dim=64, 
            mlp_hidden_dim_1=128, 
            mlp_hidden_dim_2=64, 
            mlp_hidden_dim_3=32, 
            mlp_dropout_1=0.3,
            mlp_dropout_2=0.2,
            mlp_dropout_3=0.1,
            heads=4, 
            lead_dim=16, 
            dropout=0.2, 
            edge_dim=3, 
            use_graph=True
        ):
        super().__init__()

        self.use_graph = use_graph
        self.gru = nn.GRU(n_features + 4, dim, batch_first=True)
        self.city = nn.Embedding(n_cities, dim)

        self.graph = GraphAttention(dim, edge_dim, heads) if use_graph else None

        self.norm = nn.LayerNorm(dim)
        self.lead = nn.Embedding(C.MAX_HORIZON, lead_dim)

        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * dim + lead_dim + 4, mlp_hidden_dim_1), 
            nn.ReLU(),
            nn.Dropout(mlp_dropout_1), 

            nn.Linear(mlp_hidden_dim_1, mlp_hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(mlp_dropout_2),

            nn.Linear(mlp_hidden_dim_2, mlp_hidden_dim_3),
            nn.ReLU(),
            nn.Dropout(mlp_dropout_3),
            
            nn.Linear(mlp_hidden_dim_3, len(C.CLASS_NAMES)))

    def forward(self, x, cal_past, cal_future, edge):
        """x [B, L, N, F], cal_past [B, L, 4], cal_future [B, H, 4], edge [B, N, N, E]
        returns logits [B, N, H, classes] and attention [B, heads, to, from] (or None)"""
        B, L, N, _ = x.shape
        seq = torch.cat([x, cal_past[:, :, None].expand(-1, -1, N, -1)], -1)
        _, h = self.gru(seq.transpose(1, 2).reshape(B * N, L, -1))
        own = h[-1].view(B, N, -1) + self.city.weight
        msg, att = self.graph(own, edge) if self.use_graph else (torch.zeros_like(own), None)
        state = self.drop(torch.cat([self.norm(own), msg], -1))
        H = cal_future.shape[1]
        lead = self.lead.weight[:H]
        z = torch.cat([state[:, :, None].expand(-1, -1, H, -1),
                       lead.expand(B, N, -1, -1),
                       cal_future[:, None].expand(-1, N, -1, -1)], -1)
        return self.head(z), att
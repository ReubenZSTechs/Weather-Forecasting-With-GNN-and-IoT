"""
The rain GNN, in plain PyTorch.

  1. GRU             : reads the last 48 hours of every city -> one summary vector per city
  2. Graph attention : every city collects messages from the other cities. How much it listens depends
                       on both summaries, the distance, and whether the wind blows from there to here
  3. MLP             : summary + messages + lead hour + calendar -> 4 class scores for each hour 1..48

Shapes: B = batch, L = hours of history, N = cities, F = features, H = hours to predict, D = dim.
"""
import torch
from torch import nn
from torch.nn import functional as func

from ml.src.config import CONFIG

CALENDAR_DIM = 4      # sin/cos of the hour and of the day of the year
EDGE_DIM = 3          # closeness, wind, closeness * wind


class GraphAttention(nn.Module):
    """One round of messages between the cities."""

    def __init__(self, dim: int, edge_dim: int, heads: int = 4):
        super().__init__()

        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")

        self.heads = heads
        self.head_dim = dim // heads

        self.query_layer = nn.Linear(dim, dim)
        self.key_layer = nn.Linear(dim, dim)
        self.value_layer = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(self.head_dim)
        self.key_norm = nn.RMSNorm(self.head_dim)

        self.edge_layer = nn.Linear(edge_dim, heads)
        self.output_layer = nn.Linear(dim, dim)

        # Score of "listen to nobody", so that useless neighbours can be ignored
        self.nobody_score = nn.Parameter(torch.zeros(heads))

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, D] -> [B, N, heads, head_dim]"""
        return x.view(x.size(0), x.size(1), self.heads, self.head_dim)

    def forward(self, city_state: torch.Tensor, edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """city_state [B, N, D], edges [B, to, from, E] -> messages [B, N, D], attention [B, heads, to, from]"""
        batch_size, n_cities, dim = city_state.shape

        query = self.query_norm(self.split_heads(self.query_layer(city_state)))
        key = self.key_norm(self.split_heads(self.key_layer(city_state)))
        value = func.gelu(self.split_heads(self.value_layer(city_state)))

        # 1. How interesting is each sender for each receiver?
        scores = torch.einsum("bihd,bjhd->bhij", query, key) / self.head_dim ** 0.5
        scores = scores + self.edge_layer(edges).permute(0, 3, 1, 2)

        # 2. A city does not send messages to itself
        itself = torch.eye(n_cities, dtype=torch.bool, device=city_state.device)
        scores = scores.masked_fill(itself, float("-inf"))

        # 3. Turn the scores into weights, with "nobody" as one extra sender that sends nothing
        nobody = self.nobody_score.view(1, -1, 1, 1).expand(batch_size, -1, n_cities, 1)
        weights = torch.cat([scores, nobody], dim=-1).softmax(dim=-1)
        attention = weights[..., :n_cities]

        # 4. Weighted sum of the values
        messages = torch.einsum("bhij,bjhd->bihd", attention, value).reshape(batch_size, n_cities, dim)
        return self.output_layer(messages), attention


class RainGNN(nn.Module):
    """Predicts the rain class of every city for each of the next 48 hours."""

    def __init__(self,
            n_features: int,
            n_cities: int,
            dim: int = 64,
            mlp_hidden_dim_1: int = 128,
            mlp_hidden_dim_2: int = 64,
            mlp_hidden_dim_3: int = 32,
            mlp_dropout_1: float = 0.3,
            mlp_dropout_2: float = 0.2,
            mlp_dropout_3: float = 0.1,
            heads: int = 4,
            lead_dim: int = 16,
            dropout: float = 0.2,
            use_graph: bool = True
        ):
        super().__init__()
        self.use_graph = use_graph

        # 1. History of each city
        self.gru_layer = nn.GRU(n_features + CALENDAR_DIM, dim, batch_first=True)
        self.city_embedding = nn.Embedding(n_cities, dim)

        # 2. Messages between the cities
        self.graph_layer = GraphAttention(dim, EDGE_DIM, heads) if use_graph else None
        self.norm_layer = nn.LayerNorm(dim)

        # 3. Prediction
        self.lead_embedding = nn.Embedding(CONFIG["MAX_HORIZON"], lead_dim)
        self.dropout_layer = nn.Dropout(dropout)
        self.mlp_layer = nn.Sequential(
            nn.Linear(2 * dim + lead_dim + CALENDAR_DIM, mlp_hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(mlp_dropout_1),

            nn.Linear(mlp_hidden_dim_1, mlp_hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(mlp_dropout_2),

            nn.Linear(mlp_hidden_dim_2, mlp_hidden_dim_3),
            nn.ReLU(),
            nn.Dropout(mlp_dropout_3),

            nn.Linear(mlp_hidden_dim_3, len(CONFIG["CLASS_NAMES"]))
        )

    def summarise_history(self, weather: torch.Tensor, calendar_past: torch.Tensor) -> torch.Tensor:
        """Read the history of every city with the same GRU -> [B, N, D]"""
        batch_size, n_hours, n_cities, _ = weather.shape

        calendar = calendar_past[:, :, None].expand(-1, -1, n_cities, -1)
        history = torch.cat([weather, calendar], dim=-1)                                    # [B, L, N, F + 4]
        history = history.transpose(1, 2).reshape(batch_size * n_cities, n_hours, -1)       # [B * N, L, F + 4]

        _, last_state = self.gru_layer(history)
        summary = last_state[-1].view(batch_size, n_cities, -1)
        return summary + self.city_embedding.weight

    def forward(self, weather: torch.Tensor, calendar_past: torch.Tensor, calendar_future: torch.Tensor,
                edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        weather [B, L, N, F], calendar_past [B, L, 4], calendar_future [B, H, 4], edges [B, N, N, 3]
        -> class scores [B, N, H, 4] and attention [B, heads, to, from] (None without the graph)
        """
        # 1. One summary per city
        summary = self.summarise_history(weather, calendar_past)
        batch_size, n_cities, _ = summary.shape

        # 2. Messages from the other cities
        if self.use_graph:
            messages, attention = self.graph_layer(summary, edges)
        else:
            messages, attention = torch.zeros_like(summary), None

        state = self.dropout_layer(torch.cat([self.norm_layer(summary), messages], dim=-1))  # [B, N, 2D]

        # 3. Predict every hour from the same state plus what is known about that hour
        n_hours = calendar_future.size(1)
        decoder_input = torch.cat([
            state[:, :, None].expand(-1, -1, n_hours, -1),
            self.lead_embedding.weight[:n_hours].expand(batch_size, n_cities, -1, -1),
            calendar_future[:, None].expand(-1, n_cities, -1, -1),
        ], dim=-1)

        return self.mlp_layer(decoder_input), attention

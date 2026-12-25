import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_add_pool
from torch_geometric.utils import scatter

class MPNNGraphPredictor(nn.Module):
    """Edge-aware message passing network using atom and bond features."""
    def __init__(self, atom_dim, edge_dim=14, hidden_dim=128, num_layers=3,
                 dropout=0.25, task="classification", pooling="mean"):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if task not in {"classification", "regression"}:
            raise ValueError("Invalid task")
        if pooling not in {"mean", "sum"}:
            raise ValueError("Invalid pooling")
        self.dropout, self.pooling = dropout, pooling
        self.node_encoder = nn.Linear(atom_dim, hidden_dim)
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.message_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
            ) for _ in range(num_layers)
        ])
        self.updates = nn.ModuleList([
            nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = self.node_encoder(data.x)
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is None:
            raise ValueError("MPNN requires bond edge_attr in the molecular graph data")
        edge = self.edge_encoder(edge_attr.float())
        src, dst = data.edge_index
        for message_mlp, update, norm in zip(self.message_mlps, self.updates, self.norms):
            messages = message_mlp(torch.cat([x[src], x[dst], edge], dim=-1))
            aggregated = scatter(messages, dst, dim=0, dim_size=x.size(0), reduce="add")
            updated = update(aggregated, x)
            if updated.size(0) > 1:
                updated = norm(updated)
            x = F.relu(updated)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = global_add_pool(x, data.batch) if self.pooling == "sum" else global_mean_pool(x, data.batch)
        return self.head(pooled).view(-1)

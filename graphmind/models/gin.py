import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool

class GINGraphPredictor(nn.Module):
    """GIN graph-level predictor for molecular classification and regression."""
    def __init__(self, atom_dim, hidden_dim=128, num_layers=3,
                 dropout=0.25, task="classification", pooling="mean", train_eps=True):
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be >= 2")
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if pooling not in {"mean", "sum"}:
            raise ValueError("pooling must be mean or sum")
        self.dropout, self.pooling = dropout, pooling
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            in_dim = atom_dim if i == 0 else hidden_dim
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp, train_eps=train_eps))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data):
        x = data.x
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, data.edge_index)
            if x.size(0) > 1:
                x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = global_add_pool(x, data.batch) if self.pooling == "sum" else global_mean_pool(x, data.batch)
        return self.head(pooled).view(-1)

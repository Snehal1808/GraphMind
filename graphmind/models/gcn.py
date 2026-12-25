import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool

class GCNGraphPredictor(nn.Module):
    """Graph-level GCN for molecular classification or regression."""
    def __init__(self, atom_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.25, task: str = "classification", pooling: str = "mean"):
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be >= 2")
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        self.task, self.pooling, self.dropout = task, pooling, dropout
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        dims = [atom_dim] + [hidden_dim] * num_layers
        for i in range(num_layers):
            self.convs.append(GCNConv(dims[i], dims[i+1]))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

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

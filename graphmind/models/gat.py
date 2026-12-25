import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_add_pool

class GATGraphPredictor(nn.Module):
    """Multi-head graph attention network for graph-level molecular prediction."""
    def __init__(self, atom_dim, hidden_dim=128, num_layers=3, heads=4,
                 dropout=0.25, task="classification", pooling="mean"):
        super().__init__()
        if num_layers < 2: raise ValueError("num_layers must be >= 2")
        if hidden_dim % heads: raise ValueError("hidden_dim must be divisible by heads")
        if task not in {"classification","regression"}: raise ValueError("Invalid task")
        if pooling not in {"mean","sum"}: raise ValueError("Invalid pooling")
        self.dropout, self.pooling = dropout, pooling
        per_head = hidden_dim // heads
        self.convs = nn.ModuleList([GATConv(atom_dim if i == 0 else hidden_dim,
            per_head, heads=heads, concat=True, dropout=dropout, add_self_loops=True)
            for i in range(num_layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.ELU(),
                                  nn.Dropout(dropout),nn.Linear(hidden_dim,1))
    def forward(self,data):
        x=data.x
        for conv,norm in zip(self.convs,self.norms):
            x=conv(x,data.edge_index)
            if x.size(0)>1: x=norm(x)
            x=F.elu(x)
            x=F.dropout(x,p=self.dropout,training=self.training)
        pooled=global_add_pool(x,data.batch) if self.pooling=="sum" else global_mean_pool(x,data.batch)
        return self.head(pooled).view(-1)

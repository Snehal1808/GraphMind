import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool, global_add_pool

class GraphSAGEGraphPredictor(nn.Module):
    """GraphSAGE graph-level model for molecular classification/regression."""
    def __init__(self, atom_dim, hidden_dim=128, num_layers=3, dropout=0.25, task="classification", pooling="mean"):
        super().__init__()
        if num_layers < 2: raise ValueError("num_layers must be >= 2")
        if task not in {"classification", "regression"}: raise ValueError("Invalid task")
        if pooling not in {"mean", "sum"}: raise ValueError("Invalid pooling")
        self.dropout, self.pooling = dropout, pooling
        dims=[atom_dim]+[hidden_dim]*num_layers
        self.convs=nn.ModuleList([SAGEConv(dims[i],dims[i+1],aggr="mean") for i in range(num_layers)])
        self.norms=nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head=nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1))
    def forward(self,data):
        x=data.x
        for conv,norm in zip(self.convs,self.norms):
            x=conv(x,data.edge_index)
            if x.size(0)>1: x=norm(x)
            x=F.relu(x); x=F.dropout(x,p=self.dropout,training=self.training)
        pooled=global_add_pool(x,data.batch) if self.pooling=="sum" else global_mean_pool(x,data.batch)
        return self.head(pooled).view(-1)

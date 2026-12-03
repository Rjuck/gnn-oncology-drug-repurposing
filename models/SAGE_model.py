import dgl.nn as dglnn
import torch.nn as nn
import torch.nn.functional as F

class SAGEModel(nn.Module):
    def __init__(self, g, h_dim, dropout=0.2, aggregator='mean'):   # aggregator: mean, pool, lstm
        super().__init__()
        self.node_embeds = nn.ModuleDict({
            nt: nn.Embedding(g.num_nodes(nt), h_dim) for nt in g.ntypes
        })
        for emb in self.node_embeds.values():
            nn.init.xavier_uniform_(emb.weight)

        def make_conv():
            return dglnn.HeteroGraphConv({
                et: dglnn.SAGEConv(h_dim, h_dim, aggregator_type=aggregator, feat_drop=dropout) for et in g.canonical_etypes
            }, aggregate='sum')
        
        self.conv1, self.conv2 = make_conv(), make_conv()
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        h = {nt: emb.weight for nt, emb in self.node_embeds.items()}
        h = self.conv1(g, h)
        h = {nt: self.dropout(F.relu(x)) for nt, x in h.items()}
        h = self.conv2(g, h)
        return h
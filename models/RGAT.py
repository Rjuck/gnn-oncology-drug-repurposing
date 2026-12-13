import torch.nn as nn
import dgl.nn as dglnn
import torch.nn.functional as F
import torch 

class RGATModel(nn.Module):
    def __init__(self, g, h_dim, dropout=0.2, num_heads=1):
        super().__init__()
        self.node_embeds = nn.ModuleDict({
            ntype: nn.Embedding(g.num_nodes(ntype), h_dim) for ntype in g.ntypes
        })
        for emb in self.node_embeds.values():
            nn.init.xavier_uniform_(emb.weight)

        def make_conv():
            return dglnn.HeteroGraphConv({
                etypes: dglnn.GATConv(h_dim, h_dim, num_heads=num_heads,
                                        feat_drop=dropout, attn_drop=dropout,
                                        allow_zero_in_degree=True)
                for etypes in g.canonical_etypes
            }, aggregate='sum')
        
        self.conv1, self.conv2 = make_conv(), make_conv()
        self.self_loop1 = nn.ModuleDict({ntype: nn.Linear(h_dim, h_dim, bias=False) for ntype in g.ntypes})
        self.self_loop2 = nn.ModuleDict({ntype: nn.Linear(h_dim, h_dim, bias=False) for ntype in g.ntypes})
        self.dropout = nn.Dropout(dropout)

    def _layer(self, conv, self_lin, g, h):
        out = conv(g, h)    # dict: ntype -> tensor [n_nodes, num_heads, h_dim]
        new = {}
        for ntype, x in h.items():
            z = self_lin[ntype](x)
            if ntype in out:
                msg = out[ntype].mean(dim=1)    # .mean(dim=1): it is the head dimensione ==> we do the mean of the heads opinion
                z = z + msg
            new[ntype] = z
        return new
    
    def forward(self, g):
        h = {ntype: emb.weight for ntype, emb in self.node_embeds.items()}
        h = self._layer(self.conv1, self.self_loop1, g, h)
        h = {ntype: self.dropout(F.relu(emb)) for ntype, emb in h.items()}
        h = self._layer(self.conv2, self.self_loop2, g, h)
        return h

import torch.nn as nn

"""
No message passing, only free embedding
"""
class NoEncoderModel(nn.Module):
    def __init__(self, g, h_dim):
        super().__init__()
        self.node_embeds = nn.ModuleDict({
            node_type: nn.Embedding(g.num_nodes(node_type), h_dim) for node_type in g.ntypes
        })

        for emb in self.node_embeds.values():
            nn.init.xavier_uniform_(emb.weight)
    
    def forward(self, g):
        return {node_type: emb.weight for node_type, emb in self.node_embeds.items()}
import torch.nn as nn
import torch


class TransRDecoder(nn.Module):
    def __init__(self, h_dim, h_dim_rel=None):
        super().__init__()
        h_dim_rel = h_dim_rel or h_dim  
        self.rel = nn.Parameter(torch.empty(h_dim_rel))     # Relation specific translation vector
        # TODO: noi abbiamo come relazione target solo indication, ma ci sono altre relazioni nel grafo che legano drg -> gen e dis -> gen
        self.Matrix_projection = nn.Parameter(torch.empty(h_dim_rel, h_dim))    # Linear matrix that translate embedding from node space to relation space 
        nn.init.xavier_uniform_(self.rel.unsqueeze(0))
        nn.init.xavier_uniform_(self.Matrix_projection)

    def forward(self, src_emb, dst_emb):
        src_proj = src_emb @ self.Matrix_projection.T
        dst_proj = dst_emb @ self.Matrix_projection.T
        return -torch.linalg.norm(src_proj + self.rel - dst_proj, p=2, dim=1)
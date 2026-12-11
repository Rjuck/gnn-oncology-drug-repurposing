import torch.nn as nn
import torch

"""
Computing the probability of the existance of a relation between two nodes
DistMult = Distance multiplicative --> standard algorithm it is the simplest for link prediction on KG
"""
class DistMultDecoder(nn.Module):
    def __init__(self, h_dim):
        super().__init__()
        # Ogni relazione ha una coordinata diagonale nello spazio latente
        self.name = "DistMultDecoder"
        self.W = nn.Parameter(torch.randn(h_dim))                                   # memorizziamo solo il vettore con i valori della diagonale, perché tanto gli altri valori sono 0

    def forward(self, src_emb, dst_emb):
        # Calcola lo score lineare bilineare: src * W * dst
        return torch.sum(src_emb * self.W * dst_emb, dim=-1)

    def score_all(self, dis_emb, drug_emb, dst):
        return (dis_emb[dst] * self.W) @ drug_emb.T
    
    

import torch.nn as nn
import torch

class TransRDecoder(nn.Module):
    def __init__(self, g, h_dim, h_dim_rel=None, gamma=1.0):
        super().__init__()
        h_dim_rel = h_dim_rel or h_dim
        self.name = "TransR"

        self.rel = nn.ParameterDict({       # Relation specific translation vector
            str(edge_type): nn.Parameter(torch.empty(h_dim_rel)) for edge_type in g.canonical_etypes()     
        })

        self.Matrix_projections = nn.ParameterDict({
            str(edge_type): nn.Parameter(torch.empty(h_dim_rel, h_dim)) for edge_type in g.canonical_etypes()    # Linear matrix that translate embedding from node space to relation space 
        })

        self.gamma = nn.Parameter(torch.tensor(gamma)) # TODO: gamma can be a learnable parameters, to keep in mind if needed as a test
        for i in list(self.rel.velues()) + list(self.Matrix_projections.values()):
            nn.init.xavier_uniform_(p.unsqueeze(0) if p.dim() == 1 else i)    
    
    def score(self, etype, src_emb, dst_emb):
        edge_type = str(etype)
        src_proj = src_emb @ self.Matrix_projections[edge_type].T
        dst_proj = dst_emb @ self.Matrix_projections[edge_type].T
        result = src_proj + self.rel[edge_type] - dst_proj
        return -torch.linalg.norm(input, ord=2, dim=-1)   
        
    # TODO: sistemare il metodo forward e score_all così che usino il metodo score per ogni tipo di relazion
    def forward(self, src_emb, dst_emb):                # src=drug, dst=dis ==> self.rel + drug_proj ≈ dis_proj 
        src_proj = src_emb @ self.Matrix_projections.T       
        dst_proj = dst_emb @ self.Matrix_projections.T
        input = dst_proj + self.rel - src_proj       
        dist = torch.linalg.norm(input, ord=2, dim=-1)   
        return self.gamma - dist

    def score_all(self, dis_emb, drug_emb, dst):
        dis_proj = dis_emb[dst] @ self.Matrix_projections.T
        drug_proj = drug_emb @ self.Matrix_projections.T
        diff = dis_proj.unsqueeze(1) + self.rel - drug_proj.unsqueeze(0)            # Pytorch broadcasting principle
        dist = torch.linalg.norm(diff, ord=2, dim=-1)
        return self.gamma - dist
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
        
        self.rel = nn.Parameter(torch.empty(h_dim_rel))
        # Linear matrix that translate embedding from node space to relation space
        self.matrix_projections = nn.Parameter(torch.empty(h_dim_rel, h_dim)) 

        self.gamma = nn.Parameter(torch.tensor(gamma)) # TODO: gamma can be a learnable parameters, to keep in mind if needed as a test
        
        nn.init.xavier_uniform_(self.rel.unsqueeze(0))
        nn.init.xavier_uniform_(self.matrix_projections.unsqueeze(0))

    def forward(self, etype, src_emb, dst_emb):                # src=drug, dst=dis ==> self.rel + drug_proj ≈ dis_proj 
        src_proj = src_emb @ self.matrix_projections.T       
        dst_proj = dst_emb @ self.matrix_projections.T
        input = dst_proj + self.rel - src_proj       
        dist = torch.linalg.norm(input, ord=2, dim=-1)
        dist = self.score(etype, src_emb, dst_emb)   
        return self.gamma - dist

    def score_all(self, dis_emb, drug_emb, dst):
        dis_proj = dis_emb[dst] @ self.matrix_projections.T
        drug_proj = drug_emb @ self.matrix_projections.T
        diff = dis_proj.unsqueeze(1) + self.rel - drug_proj.unsqueeze(0)            # Pytorch broadcasting principle
        dist = torch.linalg.norm(diff, ord=2, dim=-1)
        return self.gamma - dist


class TransRDecoder2(nn.Module):    # Multirelational version
    """
    g           : DGL graph (needed to obtain g.canonical_etypes)
    h_dim       : embedding dimension (must be equal to the encoder)
    h_dim_rel   : projection-space for each type of relation; default equal to h_dim
    gamma       : margin, it is incorporated into the score as (gamma - distance), to mantain the compatibility with BCEwithLogitLoss
    relations   : list of canonical edge types used to create Matrix_projections; if None all the edge types will be used

    """
    def __init__(self, g, h_dim, h_dim_rel=None, gamma=1.0, relations=None):
        super().__init__()
        rel_list = relations if relations is not None else g.canonical_etypes

        h_dim_rel = h_dim_rel or h_dim
        self.name = "TransR2"

        self.rel = nn.ParameterDict({       # Relation specific translation vector
            self._key(edge_type): nn.Parameter(torch.empty(h_dim_rel)) for edge_type in rel_list    
        })

        self.matrix_projections = nn.ParameterDict({
            self._key(edge_type): nn.Parameter(torch.empty(h_dim_rel, h_dim)) for edge_type in rel_list    # Linear matrix that translate embedding from node space to relation space 
        })

        for i in list(self.rel.values()):
            nn.init.xavier_uniform_(i.unsqueeze(0))
        for i in list(self.matrix_projections.values()):
            nn.init.xavier_uniform_(i)
        
        self.gamma = nn.Parameter(torch.tensor(gamma)) # TODO: gamma can be a learnable parameters, to keep in mind if needed as a test

    @staticmethod
    def _key(etype):
        # Not really usefull at the moment, but in future this will prevent conflict between relations 
        # with the same name but different type o nodes
        return "__".join(etype)

    def _project(self, key, emb):
        return emb @ self.matrix_projections[key].T

    def forward(self, etype, src_emb, dst_emb):
        """Compute the score for already coupled nodes (training set): src_emb[i] with dst_emb[i]"""
        key = self._key(etype)

        src_proj = src_emb @ self.matrix_projections[key].T
        dst_proj = dst_emb @ self.matrix_projections[key].T
        dist = torch.norm(src_proj + self.rel[key] - dst_proj, p=2, dim=-1)  # src=drug, dst=dis ==> self.rel + drug_proj ≈ dis_proj 

        return self.gamma - dist

    """
    Compute the score for each 'src' coupled with each 'dst' entity, to perform filtered ranking.
    Etype is needed to find the right dimension of the relation in matrix_projection.
    """
    def score_all(self, etype, node1_emb, node2_emb, dst):  # node1 = dst, node2 = src
        key = self._key(etype)

        node1_proj = node1_emb[dst] @ self.matrix_projections[key].T     # [n_dst_node, h_dim_rel]   n_src_node = number of node of that type
        node2_proj = node2_emb @ self.matrix_projections[key].T     # [n_src_node, h_dim_rel]  n_src_node = number of node of that type

        diff = node1_proj.unsqueeze(1) + self.rel[key] - node2_proj.unsqueeze(0)            # [n_src_node, n_dst_node, h_dim_rel]: Pytorch broadcasting principle
        dist = torch.linalg.norm(diff, ord=2, dim=-1)
        return self.gamma - dist

# Wrapper to adapt the TransR multirelational decoder to the function evaluate
class DecoderWrapper(nn.Module):
    def __init__(self, decoder, etype, name):
        super().__init__()
        self.decoder = decoder
        self.etype_target = etype
        self.name = name

    def forward(self, src_emb, dst_emb):
        return self.decoder(self.etype_target, src_emb, dst_emb)
    
    def score_all(self, node1_emb, node2_emb, dst):
        return self.decoder.score_all(self.etype_target, node1_emb, node2_emb, dst)
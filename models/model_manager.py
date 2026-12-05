from models.no_encoder import NoEncoderModel
from models.RGCN_model import *
from models.SAGE_model import *
from models.no_encoder import *

def build_model(model_name, train_g, h_dim, dropout):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(train_g, h_dim, dropout)
        case "sage":
            encoder = SAGEModel(train_g, h_dim, dropout)
        case "noencodermodel": # Shallow Embedding
            encoder = NoEncoderModel(train_g, h_dim)
        case _:
            supported = ["rgcn", "sage"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder
from models import TransR_model
from models.no_encoder import NoEncoderModel
from models.RGCN_model import *
from models.SAGE_model import *
from models.no_encoder import *
from models.decoder import *

def build_model(model_name, train_g, h_dim, dropout=0, h_dim_rel=None, gamma=1.0):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(train_g, h_dim, dropout)
        case "sage":
            encoder = SAGEModel(train_g, h_dim, dropout)
        case "noencodermodel": # Shallow Embedding
            encoder = NoEncoderModel(train_g, h_dim)
        case "transr":
            encoder = NoEncoderModel(train_g, h_dim)
            decoder = TransRDecoder(g, h_dim, h_dim_rel, gamma)
            return encoder, decoder 
        case _:
            supported = ["rgcn", "sage", "NoEncoderModel", "transr"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder
from models.RGCN_model import *
from models.SAGE_model import *

def build_model(model_name, train_g, h_dim, dropout):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(train_g, h_dim, dropout)
        case "sage":
            encoder = SAGEModel(train_g, h_dim, dropout)
        case _:
            supported = ["rgcn", "sage"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder
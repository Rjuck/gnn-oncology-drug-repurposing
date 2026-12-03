from models.RGCN_model import *

def build_model(model_name, train_g, h_dim, dropout):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(train_g, h_dim, dropout)
            decoder = DistMultDecoder(h_dim)
        case "sage":
            raise NotImplementedError("SAGE non ancora implementato")
        case _:
            supported = ["rgcn", "sage"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder, decoder
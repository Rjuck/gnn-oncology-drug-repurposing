from models.RGAT import RGATModel
from models.decoder import DecoderWrapper
from models.no_encoder import NoEncoderModel
from models.RGCN_model import *
from models.SAGE_model import *
from models.no_encoder import *
from models.decoder import *

def build_model(model_name, train_g, h_dim, dropout=0, aggregator='mean', num_heads=0):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(g=train_g, h_dim=h_dim, dropout=dropout)
        case "sage":
            encoder = SAGEModel(g=train_g, h_dim=h_dim, dropout=dropout, aggregator=aggregator)
        case "noencodermodel": # Shallow Embedding
            encoder = NoEncoderModel(g=train_g, h_dim=h_dim)
        case "rgat":
            encoder = RGATModel(g=train_g, h_dim=h_dim, dropout=dropout, num_heads=num_heads)
        case _:
            supported = ["RGCN", "SAGE", "NoEncoderModel", "RGAT"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder

def build_decoder(decoder_name, train_g, h_dim, h_dim_rel=None, gamma=1.0, etype=None):
    match decoder_name.lower():
        case "distmult":
            decoder = DistMultDecoder(h_dim=h_dim)
        case "transr":
            decoder = TransRDecoder(g=train_g, h_dim=h_dim, h_dim_rel=h_dim_rel, gamma=gamma)
        case "transr2":
            true_decoder = TransRDecoder2(g=train_g, h_dim=h_dim, h_dim_rel=h_dim_rel, gamma=gamma)
            decoder = DecoderWrapper(decoder=true_decoder, etype=etype, name=true_decoder.name)
        case _:
            supported = ["DistMult", "transr", "transr2"]
            raise ValueError(f"Decoder '{decoder_name}' not supported. Choose between {supported}")
    
    return decoder
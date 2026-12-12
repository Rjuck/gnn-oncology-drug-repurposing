from models.decoder import DecoderWrapper
from models.no_encoder import NoEncoderModel
from models.RGCN_model import *
from models.SAGE_model import *
from models.no_encoder import *
from models.decoder import *

def build_model(model_name, train_g, h_dim, dropout=0):
    match model_name.lower():
        case "rgcn":
            encoder = RGCNModel(train_g, h_dim, dropout)
        case "sage":
            encoder = SAGEModel(train_g, h_dim, dropout)
        case "noencodermodel": # Shallow Embedding
            encoder = NoEncoderModel(train_g, h_dim)
        # case "transr":
        #     encoder = NoEncoderModel(train_g, h_dim)
        #     decoder = TransRDecoder(train_g, h_dim, h_dim_rel, gamma)
        #     return encoder, decoder 
        case _:
            supported = ["RGCN", "SAGE", "NoEncoderModel"]
            raise ValueError(f"Model '{model_name}' not supported. Choose between {supported}")
    
    return encoder

def build_decoder(decoder_name, train_g, h_dim, h_dim_rel=None, gamma=1.0, etype=None):
    match decoder_name.lower():
        case "distmult":
            decoder = DistMultDecoder(h_dim)
        case "transr":
            true_decoder = TransRDecoder(train_g, h_dim, h_dim_rel, gamma)
        case "transr2":
            true_decoder = TransRDecoder2(train_g, h_dim, h_dim_rel, gamma)
            decoder = DecoderWrapper(true_decoder, etype, true_decoder.name)
        case _:
            supported = ["DistMult", "sage", "NoEncoderModel", "transr", "transr2"]
            raise ValueError(f"Decoder '{decoder_name}' not supported. Choose between {supported}")
    
    return decoder
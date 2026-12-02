import torch
from models.transformer.transformer import Transformer
from models.tree_transformer_enc.transformer import TreeTransformerEnc
from models.tree_transformer_enc_dec.transformer import TreeTransformerEncDec
from models.tree_transformer_enc_dec_multiple_p.transformer import TreeTransformerMultipleP

def get_model(env, params, device):
    models = {
        "Transformer": Transformer(env.vocab,
                                        num_encoder_layers = params.num_encoder_layers,
                                        num_decoder_layers = params.num_decoder_layers,
                                        emb_dim = params.emb_dim,
                                        nhead = params.nhead, 
                                        dim_feedforward = params.dim_feedforward,
                                        dropout = params.dropout,
                                        device=device
                                    ),
                                    

        "TreeTransformerEnc": TreeTransformerEnc(
                                        env.vocab,
                                        num_encoder_layers = params.num_encoder_layers,
                                        num_decoder_layers = params.num_decoder_layers,
                                        emb_dim = params.emb_dim,
                                        n=params.branching_factor,
                                        k=params.max_depth_tree,
                                        nhead = params.nhead, 
                                        dim_feedforward = params.dim_feedforward,
                                        dropout = params.dropout,
                                        device=device
                                    ),
        "TreeTransformerEncDec": TreeTransformerEncDec(
                                        env.vocab,
                                        num_encoder_layers = params.num_encoder_layers,
                                        num_decoder_layers = params.num_decoder_layers,
                                        emb_dim = params.emb_dim,
                                        n=params.branching_factor,
                                        k=params.max_depth_tree,
                                        nhead = params.nhead, 
                                        dim_feedforward = params.dim_feedforward,
                                        dropout = params.dropout,
                                        device=device
                                    ),
        "TreeTransformerMultipleP": TreeTransformerMultipleP(
                                        env.vocab,
                                        num_encoder_layers = params.num_encoder_layers,
                                        num_decoder_layers = params.num_decoder_layers,
                                        emb_dim = params.emb_dim,
                                        n=params.branching_factor,
                                        k=params.max_depth_tree, 
                                        num_p = params.num_p,
                                        nhead = params.nhead, 
                                        dim_feedforward = params.dim_feedforward,
                                        dropout = params.dropout,
                                        device=device
                                    ),
    }
    assert params.model_name
    model = models[params.model_name]
    model.init()
    if params.reload_model_path:
        model.load_state_dict(
            torch.load(params.reload_model_path,
                       map_location=torch.device(device)))
    return model
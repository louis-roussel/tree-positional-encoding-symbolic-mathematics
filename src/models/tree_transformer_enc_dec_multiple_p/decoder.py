
import torch.nn as nn
import torch.nn.functional as F


from .embeddings import TreePositionalEmbedding, Embedding
from .masks import get_padding_mask, get_no_peak_mask

N_MAX_POSITIONS = 4096  # maximum input sequence length


    
class TreeDecoder(nn.Module):
    def __init__(self, 
                 vocab: object,
                 num_layers: int, 
                 d_model: int,
                 n:int,
                 k:int,
                 num_p: int, # number of p's to use in tree positional embedding
                 nhead: int,
                 n_words,
                 eos_index,
                 pad_index,
                 dim_feedforward: int = 2048,
                 dropout: float = 0):

        super().__init__()
        self.vocab = vocab
        self.n_words = n_words
        self.eos_index = eos_index
        self.pad_index = pad_index

        # model parameters
        self.d_model = d_model       
        self.n = n 
        self.k = k
        self.num_p = num_p
        self.hidden_dim = dim_feedforward
        self.n_heads = nhead    
        self.n_layers = num_layers
        self.dropout = dropout
        assert self.d_model % self.n_heads == 0, 'transformer dim must be a multiple of n_heads'

        # embeddings
        self.token_embedding = Embedding(self.n_words, self.d_model, padding_idx=self.pad_index)
        self.tree_positional_embedding = TreePositionalEmbedding(self.n,
                                                                 self.k,
                                                                 self.num_p,
                                                                 self.d_model,
                                                                 vocab)
        self.layer_norm_emb = nn.LayerNorm(self.d_model, eps=1e-12)
        
        self.decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model,
                                                        nhead=self.n_heads,
                                                        dim_feedforward=self.hidden_dim,
                                                        dropout=self.dropout,
                                                        layer_norm_eps =1e-12,
                                                        batch_first=True ,
                                                        norm_first=False)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=self.n_layers)


    def forward(self, tgt, src_enc=None, src_padding_mask=None):
  
        tgt = tgt.transpose(0, 1)  # batch size as dimension 0
        # Padding mask
        tgt_padding_mask = get_padding_mask(tgt, self.pad_index).to(device=tgt.device).bool()
          
        # positions 
        tree_pos_embedding = self.tree_positional_embedding(tgt,
                                                            is_encoder=False)
    
        # Here we want to have False where there are pad_idx (~ is 'not').
        mask_pad_to_zeros = ~tgt_padding_mask  

        # embeddings
        tensor = self.token_embedding(tgt)
        tensor = tensor + tree_pos_embedding.expand_as(tensor)
        tensor = self.layer_norm_emb(tensor)
        tensor = F.dropout(tensor, p=self.dropout, training=self.training)  
        tensor *= mask_pad_to_zeros.unsqueeze(-1).to(tensor.dtype) 
             
        # Attention mask to hide next tokens
        tgt_seq_len = tgt.shape[1] #slen as dim 1
        tgt_mask = get_no_peak_mask(tgt_seq_len).to(device=tgt.device).bool()

        # tensor in transformer decoder
        tensor = self.decoder(tensor, 
                              src_enc,
                              tgt_mask=tgt_mask,
                              memory_mask=None,
                              tgt_key_padding_mask=tgt_padding_mask,
                              memory_key_padding_mask=src_padding_mask) 

        # move back sequence length to dimension 0
        tensor = tensor.transpose(0, 1)

        return tensor 
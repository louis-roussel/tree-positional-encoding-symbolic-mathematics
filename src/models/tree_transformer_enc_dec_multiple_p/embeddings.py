import math
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from .tree_utils import (
    precompute_all_positions,
    path_to_index,
    get_prefix_data_with_paths
)

############# Regular (Sinusoidal) Embeddings ######################
class PositionalEmbedding(nn.Module):
    def __init__(self,
                 emb_size: int, 
                 maxlen: int = 5000):
        super(PositionalEmbedding, self).__init__()
        den = torch.exp(- torch.arange(0, emb_size, 2)* math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        self.pos_embedding = pos_embedding.unsqueeze(-2)

    def forward(self, token_embedding):
        return  self.pos_embedding[:token_embedding.size(1), :]

def Embedding(num_embeddings, embedding_dim, padding_idx=None):
    m = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
    nn.init.normal_(m.weight, mean=0, std=embedding_dim ** -0.5)
    if padding_idx is not None:
        nn.init.constant_(m.weight[padding_idx], 0)
    return m

############# Tree Positional Embedding ############################
class TreePositionalEmbedding(nn.Module):
    def __init__(self, n, k, num_p, emb_size, vocab):
        super(TreePositionalEmbedding, self).__init__()              
        self.vocab = vocab
        self.n = n
        self.k = k
        self.num_p = int(num_p) 
        # create [p_1, p_2, ..., p_(num_p)] as nn.Parameters in range [0.65, 0.99] evenly spaced
        # CHANGED P, NEED TO MAKE UPDATE TO REST OF CODE TO ASSUME P IS A LIST OF PARAMETERS, NOT A SINGLE SCALAR
        self.p = nn.Parameter(torch.linspace(0.65, 0.99, self.num_p)) 
        self.precomputed_positions = precompute_all_positions(n, k)
        self.project_linear = nn.Linear(num_p*n*k, 
                                         emb_size, 
                                         bias=True)
    
    def forward(self, src, is_encoder=True): 
        # src is a batch 
        # of tensor containing the ids of the words
        # e.g [0,15, 33,  4,  1, 2,  2]
        #     [0, 5, 75, 42, 14, 21, 1]
        # where 0 and 1 are start and end tokens, 2 is padding
        device = src.device
        src_list = [] 
        # this will be a list of list containing tokens
        # [Add, INT+, 2, x ]
        for tensor in src:
            tokens_list = self.vocab.undo_tensor_transform(tensor)
            src_list += [tokens_list]
        pos_embeddings = [] 
        
        for expr in src_list:
            _, path_list = get_prefix_data_with_paths(expr,
                                        partial_tree=not is_encoder) 
            if path_list == []:
                # Provide a dummy embedding or skip
                # For example, create a zero embedding with correct shape
                zero_tensor = torch.zeros(1, self.n * self.k, device=src.device)
                pos_embeddings.append(zero_tensor)
                continue
         
            # get the unique path for each token in its expression
            token_embeddings = []        
            # iterate over each the list of paths for each expression
            
            for path in path_list: 
                level = len(path)
                if level > self.k: # error handling for if max depth is exceeded
                    effective_level = self.k
                    effective_path = path[-self.k:]  # keep the k decisions closest to the node
                else:
                    effective_level = level
                    effective_path = path
                idx = path_to_index(effective_path)
                token_embeddings.append(self.precomputed_positions[effective_level][idx]) 
            # list of tensor of shape seq_length x nk
            # [ tensor([something of size nk]), ...]
            expr_embeddings = torch.stack(token_embeddings) 
            # stack all token embeddings together to make expression embedding
            # we obtain a tensor of tensor of of shape seq_length x nk
            
            #add 0 for start and end tokens  
            zero_tensor = torch.zeros(1, expr_embeddings.shape[1])  
            if is_encoder:
                expr_embeddings = torch.cat([zero_tensor, 
                                            expr_embeddings, 
                                            zero_tensor], dim=0)
            else:
                expr_embeddings = torch.cat([zero_tensor, 
                                            expr_embeddings], dim=0)
            pos_embeddings.append(expr_embeddings) # add expression embedding to the list of all expression embeddings
            
        # convert exr_pos_encodings to a tensor
        pos_embeddings = pad_sequence(pos_embeddings, batch_first=True) 
        pos_embeddings = pos_embeddings.to(device=src.device)
        # apply normalization operations from Shiv and Quark paper
        p_eff = torch.tanh(self.p) # [num_p]
        exp_range = torch.arange(0,
                            self.k,
                            device=device, 
                            dtype=pos_embeddings.dtype).repeat_interleave(
                                                            self.n) # [n*k]
        
        # 1_n ; p_n ; p_n^2 ; ... for p in [p_1, p_2, ... , p_num_p] [n*k]
        p_vals = p_eff[:, None] ** exp_range[None, :]  # [num_p, n*k]
        
        norm_factor = torch.sqrt(1 - p_eff ** 2)[:, None]                # [num_p,1]
        scaling_const = math.sqrt((self.n * self.k) / 2.0)  # scalar
        
        scaling_vector = p_vals * norm_factor * scaling_const
        scaling_vector = scaling_vector.to(device=src.device)
        # broadcast multiply to get [B, S, num_p, n*k]
        B, S, _ = pos_embeddings.shape
        pos4 = pos_embeddings.unsqueeze(2)                   # [B, S, 1, n*k]
        scale4 = scaling_vector.unsqueeze(0).unsqueeze(0)    # [1, 1, num_p, n*k]
        multi_scaled = pos4 * scale4                         # [B, S, num_p, n*k]

        # concatenate scales on feature dim -> [B, S, num_p*n*k]
        pos_concat = multi_scaled.reshape(B, S, self.num_p*self.n*self.k)  

        # project to model dim
        out = self.project_linear(pos_concat)                # [B, S, emb_size]
        
        return out
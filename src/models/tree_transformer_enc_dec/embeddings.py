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
    def __init__(self,n, k, emb_size, vocab):
        super(TreePositionalEmbedding, self).__init__()              
        self.vocab = vocab
        self.n = n
        self.k = k 
        self.p = nn.Parameter(torch.tensor(0.9)) 
        self.precomputed_positions = precompute_all_positions(n, k)
        self.project_linear = nn.Linear(n*k, 
                                         emb_size, 
                                         bias=True)
    def forward(self, src, is_encoder=True): 
        # src is a batch 
        # of tensor containing the ids of the words
        # e.g [0,154,33,4,1,2,2]
        #     [0,5,75,42,14,21,1]
        # where 0 and 1 are start and end tokens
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
        
        # apply normalization operations from Shiv and Quark paper
        p_eff = torch.tanh(self.p)
        exp_range = torch.arange(0,
                                  self.k,
                                  device=tensor.device,
                                  dtype=tensor.dtype)
        p_vals = p_eff ** exp_range
        norm_factor = torch.sqrt(1 - p_eff ** 2)
        scaling_const = torch.sqrt(torch.tensor((self.n * self.k) / 2,
                                                 device=tensor.device,
                                                   dtype=tensor.dtype))
        scaling_vector = p_vals.repeat_interleave(self.n) * norm_factor * scaling_const
        pos_embeddings = pos_embeddings.to(device=src.device)
        scaling_vector = scaling_vector.to(device=src.device)

        pos_embedding_raw = pos_embeddings * scaling_vector
        final_pos_embedding = self.project_linear(pos_embedding_raw) # linear project from dim n*k to d_model
        # pad pos embedding to match token embedding
        final_pos_embedding = pad_sequence(final_pos_embedding,
                                            batch_first=True,
                                              padding_value=0.0) 
        return final_pos_embedding
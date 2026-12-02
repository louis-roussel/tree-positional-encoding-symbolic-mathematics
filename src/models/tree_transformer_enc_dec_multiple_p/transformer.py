import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import TreeEncoder
from .decoder import TreeDecoder
from .masks import get_padding_mask
from .tree_utils import parse_prefix
class TreeTransformerMultipleP(nn.Module):
    def __init__(self,
                 vocab,
                 num_encoder_layers: int = 6,
                 num_decoder_layers: int= 6,
                 emb_dim: int = 512,
                 n=2,
                 k=24,
                 num_p=1,
                 nhead: int = 8, 
                 dim_feedforward: int = 2048,
                 dropout: float = 0,
                 device: torch.device = torch.device('cpu')):
        super(TreeTransformerMultipleP, self).__init__()  
        self.device = device 
        self.vocab = vocab  
        self.n_words = len(self.vocab.words)
        self.bos_index = self.vocab.word2id["<s>"]
        self.eos_index = self.vocab.word2id["</s>"]
        self.pad_index = self.vocab.word2id["<pad>"]
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.emb_dim = emb_dim
        self.n = n
        self.k = k
        self.num_p = num_p
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        
    
    def init(self):
        ###
        # this part is in the init function 
        # to force the precomputation after
        # the instanciation of the object
        ###
        
        self.encoder = TreeEncoder(
                                self.vocab,
                                self.num_encoder_layers,
                                self.emb_dim, #=d_model
                                self.n,
                                self.k,
                                self.num_p,
                                self.nhead,
                                self.n_words,
                                self.eos_index,
                                self.pad_index,
                                self.dim_feedforward,
                                self.dropout)
    
        self.decoder = TreeDecoder(
                                self.vocab,
                                self.num_decoder_layers,
                                self.emb_dim, #=d_model
                                self.n,
                                self.k,
                                self.num_p,
                                self.nhead,
                                self.n_words,
                                self.eos_index,
                                self.pad_index, 
                                self.dim_feedforward,
                                self.dropout)
        
        self.generator = nn.Linear(self.emb_dim, 
                                   self.n_words, bias=True)
        self.generator.weight = self.decoder.token_embedding.weight
        
        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=self.pad_index, 
                                                 reduction='mean')

    def forward(self, src, tgt):
        """
        REQUIRED
        """ 
        encoded = self.encoder(src=src) 
        # We need to create the mask here and pass 
        # it now because the decoder don't know the src tensor
        src_padding_mask = get_padding_mask(src, 
                                self.pad_index).to(device=src.device)
        decoded = self.decoder(tgt=tgt[:-1], 
                               src_enc=encoded.transpose(0,1), 
                               src_padding_mask=src_padding_mask.transpose(0,1))
        output = self.predict(decoded)
        return output

    def compute_loss(self, tgt, output):
        """
        REQUIRED
        """
        y_out = tgt[1:]
        loss = self.loss_fn(output.reshape(-1, output.shape[-1]), y_out.reshape(-1))
        return loss

    def valids_in_batch(self, output, tgt):
        """
        REQUIRED
        """
        # tgt_len: length of each sentences without PAD tokens   
        tgt_len = torch.tensor([(tgt[:,i]!=self.pad_index).sum() 
                    for i in range(tgt.shape[1])]).to(device=tgt.device)
        _, words = output.max(-1)   
        return words.eq(tgt[1:]).sum(0).eq(tgt_len-1) 

    def predict(self, decoded):
        scores = self.generator(decoded) 
        return scores
    
    def greedy_decode(self, src, max_len=500):
        memory = self.encoder(src=src)
        ys = torch.ones(1, 1).fill_(self.bos_index).type(
                            torch.long).to(device=src.device)
        for i in range(max_len-1):
            memory = memory.to(device=src.device)

            decoded = self.decoder(tgt=ys, src_enc=memory.transpose(0, 1))
            word_scores  = self.predict(decoded)

            _, words = torch.max(word_scores, dim=2) 
            next_word = words[-1:,:].item() 
            ys = torch.cat([ys, torch.ones(1, 1).type_as(
                                src.data).fill_(next_word)], dim=0) 
            if next_word == self.eos_index:
                # the tree may be invalid
                # but the hyp_verifiers re-check
                # the validity
                break  
            tokens_list = self.vocab.undo_tensor_transform(
                ys.transpose(0,1)[0])
            try :
                # if tree_valid_and_complete:
                tree = parse_prefix(tokens_list, partial_tree=False)  
                ys = torch.cat([ys, torch.ones(1, 1).type_as(
                                src.data).fill_(self.eos_index)], dim=0)
                break 
            except: 
                pass
            
        return ys

    def valid_greedy(self, src, hyp, tgt, hyp_verifier): 
        src = src.transpose(0,1).flatten().tolist() 
        src = [self.vocab.id2word[word] for word in src][1:-1]
        hyp = hyp.transpose(0,1).flatten().tolist()    
        hyp = [self.vocab.id2word[word] for word in hyp][1:-1] 
        tgt = tgt.transpose(0,1).flatten().tolist()  
        expected = [self.vocab.id2word[x] for x in tgt][1:-1]  
        check_hyp = hyp_verifier(input=src, hyp=hyp, expected=expected)
        str_out = f"src: {src}\ntgt: {expected}\nhyp: {hyp}\nverify: {check_hyp}"
        return (str_out, check_hyp)
    
    # actual function to translate input sentence into target language
    def greedy_translate(self, src_sentence: str):
        self.eval() 
        src = self.vocab.text_to_tensor(src_sentence).view(-1, 1).to(self.device)
        tgt_tokens = self.greedy_decode(src).flatten() 
        hyp = " ".join([self.vocab.id2word[word] 
                        for word in list(tgt_tokens.cpu().numpy())][1:-1])
        return hyp

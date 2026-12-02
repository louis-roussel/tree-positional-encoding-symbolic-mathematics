from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
 

class Trainer():
    def __init__(self, 
                 data_path, 
                 env, 
                 batch_size, 
                 device, 
                 epoch_size=100000, 
                 rng_train=True): 
        self.env = env
        self.batch_size = batch_size
        self.device = device
        self.data_path = data_path
        self.epoch_size = epoch_size
        self.rng_train = rng_train

    def train(self, model, optimizer):
        model.train()
        losses = 0 
        train_iter = self.env.get_dataset(self.data_path, 
                                        train=self.rng_train)
        train_dataloader = DataLoader(train_iter, 
                                      batch_size=self.batch_size, 
                                      collate_fn=train_iter.collate_fn)
 
        i = 0
        nb_data = 0
        for src, tgt in train_dataloader: 
            src = src.to(self.device)
            tgt = tgt.to(self.device) 

            # target words to predict 
            output = model(src=src, tgt=tgt)  
            loss = model.compute_loss(tgt=tgt, output=output)
            
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 5) 
            # same value as "SymbolicMathematics" LC19
            optimizer.step()
    
            nb_data += src.shape[1] #=bs
            losses += loss.item()  

            i += 1
            if nb_data > self.epoch_size:
                # losses already takes the average loss of the batch
                return losses/i 
 
        return losses/len(train_dataloader)


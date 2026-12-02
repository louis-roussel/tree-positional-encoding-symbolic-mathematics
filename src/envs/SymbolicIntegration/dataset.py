
from torch.utils.data import Dataset
import io
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import time


class MyDataset(Dataset):
    def __init__(self, 
                 vocab, 
                 path, 
                 train=False,
                 start_line=1,
                 end_line=-1):
        self.vocab = vocab
        self.path = path
        self.train = train
        self.data = []
                
        self.rng = np.random.RandomState(int(time.time()))
        
        a=start_line
        b=end_line
        
        with io.open(path, mode='r', encoding='utf-8') as file:
            i = 1
            for line in file: 
                if (i >= a and i <= b) or (b==-1 and i >= a):
                    x, y = line.split("|")[1].split("\t")
                    self.data.append([x,y])
                i += 1
            
  
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.train:
            idx = self.rng.randint(len(self.data))
        x, y = self.data[idx]
        return x, y

    # function to collate data samples into batch tesors
    def collate_fn(self, batch):
        PAD_IDX = self.vocab.word2id["<pad>"]
        src_batch, tgt_batch = [], []
        for src_sample, tgt_sample in batch:
            src_batch.append(self.vocab.text_to_tensor(src_sample))
            tgt_batch.append(self.vocab.text_to_tensor(tgt_sample))

        src_batch = pad_sequence(src_batch, padding_value=PAD_IDX)
        tgt_batch = pad_sequence(tgt_batch, padding_value=PAD_IDX)
        return src_batch, tgt_batch
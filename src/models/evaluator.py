import torch

from torch.utils.data import DataLoader 


class Evaluator():
    def __init__(self, 
                 data_path, 
                 env, 
                 batch_size, 
                 device,
                 start_line=1,
                 end_line=-1):
        self.env = env
        self.batch_size = batch_size
        self.device = device
        self.data_path = data_path
        self.start_line = start_line
        self.end_line = end_line
        
        self.data_iter = self.env.get_dataset(self.data_path, 
                                            train=False,
                                            start_line=start_line,
                                            end_line=end_line)
        
    def get_eval(self, eval_name):
        eval_funcs = {
            "eval": self.eval,  
            "greedy_eval": self.greedy_eval,
        }
        eval_func = eval_funcs[eval_name] 
        return eval_func

    def eval(self, 
             model, 
             params=None, 
             export_file=None):
        """
        Uses the model's forward function
        """
        model.eval()
        model.encoder.eval()
        model.decoder.eval()
        with torch.no_grad():
            
            dataloader = DataLoader(self.data_iter, 
                                    batch_size=self.batch_size, 
                                    collate_fn=self.data_iter.collate_fn)

            # stats
            losses = 0
            n_valid = 0
            n_total = 0 

            i=0
            for src, tgt in dataloader:            
                src = src.to(self.device)
                tgt = tgt.to(self.device)
               
                # forward
                # tgt may not be used: e.g. in MLP
                output = model(src=src, tgt=tgt) 
                loss = model.compute_loss(tgt=tgt, output=output)
            
                # stats
                valids_in_batch = model.valids_in_batch(output, tgt)
                n_valid += valids_in_batch.sum(0)
                n_total += len(valids_in_batch)
                losses += loss.item()
                 
                i+=1 
                 
                if export_file:
                    export_file.write(f"Batch {i} : {n_valid}\n")
                    export_file.write(f"=============\n")
                    export_file.write(f"{n_valid}/{n_total} ({100. * n_valid / n_total}%) equations were evaluated correctly.\n\n\n")
                    export_file.flush()
        return losses / len(dataloader), int(n_valid), int(n_total)

    def greedy_eval(self, 
                    model, 
                    params, 
                    export_file=None):
        assert params.hyp_verifier_name
        
        hyp_verifier = self.env.get_hyp_verifier(params.hyp_verifier_name)
        
        model.eval() 

        #batch size a 1
        dataloader = DataLoader(self.data_iter, 
                                batch_size=1, 
                                collate_fn=self.data_iter.collate_fn)
        
        i=self.start_line

        # stats
        n_valid = 0
        n_total = 0 
         
        for src, tgt in dataloader:
            src = src.to(self.device) 
            hyp = model.greedy_decode(src=src) 
            res, check_hyp = model.valid_greedy(src=src, 
                                                hyp=hyp, 
                                                tgt=tgt, 
                                                hyp_verifier=hyp_verifier)
            _, valid = check_hyp
            n_valid += 1 if valid else 0 
            n_total += 1 

            if export_file:
                export_file.write(f"Data {i} : {n_valid}\n")
                export_file.write(f"=============\n")
                export_file.write(f"{res}\n\n")
                export_file.write(f"{n_valid}/{n_total} ({100. * n_valid / n_total}%) equations were evaluated correctly.\n\n\n")
                export_file.flush()
            i+=1
        return res

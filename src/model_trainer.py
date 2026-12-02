import torch 
   
from envs.get_env import get_env
from models.get_model import get_model
from models.trainer import Trainer
from models.evaluator import Evaluator
from timeit import default_timer as timer


def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_model(params, logger):
    assert params.rng_train in {"True", "False"}
    rng_train  = eval(params.rng_train )
    logger.info("Start Training") 
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Using Device : {DEVICE}") 
    torch.manual_seed(0)
    env = get_env(params) 
    model = get_model(env, params, DEVICE)  

    pytorch_total_params = sum(p.numel() for p in model.parameters() 
                               if p.requires_grad)
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2

    logger.info(f"Number of trainable parameters : {pytorch_total_params}") 
    logger.info(f"Estimated model size : {round(size_all_mb)} mb") 

    model = model.to(DEVICE) 
    optimizer =  torch.optim.Adam(model.parameters(), 
                                  lr=params.learning_rate, 
                                  betas=(0.9, 0.98), 
                                  eps=1e-9)

    
    train_data_path = f"{params.exper_path}/data.train"
    valid_data_path = f"{params.exper_path}/data.valid"
    trainer = Trainer(train_data_path, 
                      env, 
                      batch_size=params.batch_size, 
                      device=DEVICE, 
                      epoch_size=params.epoch_size, 
                      rng_train=rng_train)
    evaluator = Evaluator(valid_data_path, 
                          env, 
                          batch_size=params.batch_size, 
                          device=DEVICE)


    torch.cuda.empty_cache()


    best_loss = 1e9 # init with high loss value
    
    for epoch in range(1, params.num_epochs+1):
        logger.info(f"Starting epoch {epoch}")
        start_time = timer() 
        train_loss = trainer.train(model, optimizer)
        # load 100k data then iterates on the batches 32

        torch.save(model.state_dict(), f"{params.model_export_folder}/last_epoch_model.pt")
        end_time = timer()
        logger.info(f"end of training of epoch {epoch}. Starting evaluation.")
        with torch.no_grad():
            valid_loss, n_valid, n_total  = evaluator.eval(model)
        logger.info((f"epoch: {epoch}, train_loss: {train_loss:.3f}, valid_loss: {valid_loss:.3f}, "f"epoch_time = {(end_time - start_time):.3f}s"))
        if valid_loss < best_loss :
            logger.info(f"Saving new best model last_best : {best_loss} -> new_best : {valid_loss}")
            best_loss = valid_loss
            torch.save(model.state_dict(), f"{params.model_export_folder}/best_model.pt")
        logger.info(f"{n_valid}/{n_total} ({100. * n_valid / n_total}%) equations were evaluated correctly.") 
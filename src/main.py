import argparse
import time, os
import logging
import traceback
from multiprocessing import Pool
from dataset_generator import generate_dataset
from model_trainer import train_model
 
from model_evaluator import evaluate_model
from dataset_splitter import split_dataset
from dataset_convertor import convert_dataset, convert_file

def create_parser(): 
    parser = argparse.ArgumentParser() 
    parser.add_argument("--task", type=str)
    parser.add_argument("--exper_path", type=str) # do not add "/" at the end
    parser.add_argument("--env_name", type=str)
    parser.add_argument("--use_cpu_device", type=bool, default=False)

    # for tokens
    parser.add_argument("--min_digits", type=int, default=0) 
    parser.add_argument("--max_digits", type=int, default=9) 

    # Data Generation
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--ops_probas", type=str)
    parser.add_argument("--leaves_probas", type=str)
    parser.add_argument("--min_INT", type=int, default=-3)
    parser.add_argument("--max_INT", type=int, default=3) 
    parser.add_argument("--min_ops", type=int, default=5)
    parser.add_argument("--max_ops", type=int, default=15)
    parser.add_argument("--dataset_size", type=int, default=10000)
    parser.add_argument("--generator_name", type=str)
    parser.add_argument("--max_len", type=int, default=0)#0=inf

    # Split size
    parser.add_argument("--test_valid_size",type=int,default=0)

    # Dataset Conversion
    parser.add_argument("--convert_name", type=str)
    parser.add_argument("--file_to_convert", type=str)

    # Train & Eval 
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--reload_model_path", type=str, default=None)
    # Train
    parser.add_argument("--epoch_size", type=int, default=100000)
    parser.add_argument("--dropout", type=float, default=0)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--rng_train", default="True")
    parser.add_argument("--model_export_folder", type=str, default=None)
    # Eval
    parser.add_argument("--eval_export_folder", type=str)
    parser.add_argument("--eval_name", type=str)
    parser.add_argument("--start_line", type=int, default=1)
    parser.add_argument("--end_line", type=int, default=-1) # -1: end of file. end_line is included
    parser.add_argument("--hyp_verifier_name", type=str)
    parser.add_argument("--dataset_type", type=str)
    parser.add_argument("--file_to_eval", type=str, default=None) # must be inside exper_path

    # Params for the Transformer 
    parser.add_argument("--emb_dim", type=int ,default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--dim_feedforward", type=int, default=512*4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_encoder_layers", type=int, default=6)
    parser.add_argument("--num_decoder_layers", type=int, default=6) 

    # Params for the TreeTransformer 
    parser.add_argument("--branching_factor", type=int, default=2) 
    parser.add_argument("--max_depth_tree", type=int, default=25) 
    parser.add_argument("--num_p", type=int, default=1) 
    
    

    return parser

def create_logger(path, filename):
    logger = logging.getLogger('logger')
    logger.setLevel(logging.DEBUG)
    path_logger = f"{path}/{filename}.log"
    os.makedirs(os.path.dirname(path_logger), exist_ok=True)
    # FileHandler will write logs in a file
    fh = logging.FileHandler(path_logger)
    
    fh.setLevel(logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)

    logger.addHandler(fh)
    return logger


if __name__== "__main__":
    
    parser = create_parser()
    params = parser.parse_args()
    
     

    assert params.task, "task args can't be empty"
 
    if params.task == "data_gen": 
        if params.exper_path is None:
            params.exper_path = f"dumped/{int(time.time())}"
        assert params.generator_name, f"See the generate method in {parser.env_name}/env.py"
        logger = create_logger(params.exper_path, "data")
        logger.info("Start data generation")
        n_workers = params.num_workers
        if params.num_workers == 0:
            n_workers = os.cpu_count()
        logger.info(f"Using {n_workers} workers")
        logger.info(f"CPU cores : {os.cpu_count()} ")
        logger.info(f"Params {params}")
        params.logger = logger
        if n_workers == 1: 
            generate_dataset(params)
        else:
            with Pool(n_workers) as p:
                p.map(generate_dataset, 
                        [params for _ in range(n_workers)])

    elif params.task == "split_dataset":
        assert params.exper_path
        assert params.test_valid_size
        split_dataset(params)

    elif params.task == "convert_dataset":
        assert params.env_name
        assert params.convert_name
        assert params.exper_path
        convert_dataset(params)

    elif params.task == "convert_file":
        assert params.env_name
        assert params.convert_name
        assert params.file_to_convert
        convert_file(params)

    elif params.task == "train_model":
        assert params.exper_path
        assert params.env_name
        assert params.model_name
        if params.model_export_folder is None:
            params.model_export_folder = params.exper_path

        logger = create_logger(params.model_export_folder, "train") 

        params_str = str(vars(params))
        logger.info(f"Params {params_str}")

        try:
            train_model(params, logger)
        except Exception as e:
            logger.error(e)
            logger.error(traceback.format_exc())

    elif params.task == "eval_model": 
        assert params.env_name
        assert params.exper_path
        assert params.reload_model_path
        assert params.model_name
        assert params.hyp_verifier_name
        assert params.eval_name
        assert params.dataset_type #"'valid' or 'test'" 
        evaluate_model(params)

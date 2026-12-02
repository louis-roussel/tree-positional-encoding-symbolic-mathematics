 
import torch  
import io
import os,sys
 
from envs.get_env import get_env
from models.get_model import get_model 
from models.evaluator import Evaluator 
 

def evaluate_model(params): 
    sys.set_int_max_str_digits(0)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    torch.manual_seed(0)
    if params.use_cpu_device is True: 
        DEVICE = torch.device('cpu')

    env = get_env(params) 
    assert params.reload_model_path
    assert params.dataset_type == "valid" or params.dataset_type=="test"
    model = get_model(env, params, DEVICE)  
    model = model.to(DEVICE) 

    if params.eval_export_folder is None:
        eval_export_folder = params.exper_path
    else:
        eval_export_folder = params.eval_export_folder

    os.makedirs(eval_export_folder, exist_ok=True)

    if params.file_to_eval is None:
        data_path = f"{params.exper_path}/data.{params.dataset_type}"
        export_file_path = f"{eval_export_folder}/eval_{params.dataset_type}"
    else:
        data_path = f"{params.exper_path}/{params.file_to_eval}"
        export_file_path = f"{eval_export_folder}/{params.file_to_eval}"
    
    export_file_path = export_file_path + \
                            f"_{params.hyp_verifier_name}" + \
                            f".{params.eval_name}"
    
    if not (params.start_line == 1 and params.end_line == -1): 
        export_file_path = export_file_path + \
                            f".{params.start_line}_" + \
                            f"{params.end_line}"
        
    export_file = io.open(export_file_path, 
                              mode='a', 
                              encoding='utf-8')

    evaluator = Evaluator(data_path, 
                          env, 
                          batch_size=params.batch_size,
                          start_line=params.start_line,
                          end_line=params.end_line, 
                          device=DEVICE)

    
    run_eval = evaluator.get_eval(params.eval_name)

    with torch.no_grad():
        run_eval(model=model,
                params=params, 
                export_file=export_file) 
            
    export_file.close()

import traceback
import os, io
 
from envs.get_env import get_env

from utils.timeout import TimeoutError


def generate_dataset(params):
    env = get_env(params) 
    logger = params.logger
     
    
    data_path = f"{params.exper_path}/data" 
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    file_handler = io.open(data_path, mode='a', encoding='utf-8')

    i = 0
    nb_exception = 0
    nb_timeout = 0
    while params.dataset_size=="None" or i < params.dataset_size:
        try: 
            res = env.generate(params.generator_name)
            if res is not None:
                x, y = res 
                
                file_handler.write(f"{x}\t{y}\n") 
                file_handler.flush() 
                i += 1
        except TimeoutError:
            nb_timeout += 1
            if (nb_timeout % 100 == 0):  
                logger.error(f"Nb Timeout error generation : {nb_timeout}")
        except Exception as e: 
            nb_exception += 1
            if (nb_exception % 100) == 0:
                logger.error(f"nb_exception: {nb_exception}")
            logger.error(traceback.format_exc())
    
    file_handler.close()


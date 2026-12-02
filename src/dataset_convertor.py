import os, io

from envs.get_env import get_env
 

def convert_dataset(params):
    """
    exper path with : 
        - data.train
        - data.test
        - data.valid
    output:
        - data.train
        - data.test
        - data.valid
        - data.train.{convert_name}
        - data.test.{convert_name}
        - data.valid.{convert_name}
    You need to modify the names after the conversion
    """
    assert params.convert_name

    env = get_env(params) 

    data_path = f"{params.exper_path}"  
    
    train_file = f"{data_path}/data.train"
    test_file = f"{data_path}/data.test"
    valid_file = f"{data_path}/data.valid" 

    assert os.path.isfile(train_file)
    assert os.path.isfile(test_file)
    assert os.path.isfile(valid_file)

    train_file_converted = io.open(f"{train_file}.{params.convert_name}", 
                                   mode='w', 
                                   encoding='utf-8')
    test_file_converted = io.open(f"{test_file}.{params.convert_name}", 
                                  mode='w', 
                                  encoding='utf-8')
    valid_file_converted = io.open(f"{valid_file}.{params.convert_name}", 
                                   mode='w', 
                                   encoding='utf-8')
    
    convertor = env.get_convertor(params.convert_name)

    with open(train_file) as f:
        for _, line in enumerate(f): 
            line = convertor(line)
            train_file_converted.write(line)

    with open(test_file) as f:
        for _, line in enumerate(f): 
            line = convertor(line)
            test_file_converted.write(line)

    with open(valid_file) as f:
        for _, line in enumerate(f): 
            line = convertor(line)
            valid_file_converted.write(line)

    train_file_converted.close()
    test_file_converted.close()
    valid_file_converted.close()


def convert_file(params):
    assert params.convert_name

    env = get_env(params) 
    file_to_convert = f"{params.file_to_convert}"   

    assert os.path.isfile(file_to_convert) 

    file_converted = io.open(f"{file_to_convert}.{params.convert_name}", 
                             mode='w', 
                             encoding='utf-8') 
    convertor = env.get_convertor(params.convert_name)

    with open(file_to_convert) as f:
        for _, line in enumerate(f): 
            line = convertor(line)
            file_converted.write(line)
 
    file_converted.close()
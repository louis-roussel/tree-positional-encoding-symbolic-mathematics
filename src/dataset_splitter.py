import os
from collections import Counter
import numpy as np
import io 

def revlex(s):
    return tuple(-ord(c) for c in s)

def split_dataset(params):
    exper_path = params.exper_path
    test_valid_size = params.test_valid_size
    data_file = exper_path + '/data'
    data_file_counts = exper_path + '/data.counts'
    assert os.path.isfile(data_file) 
    assert not os.path.isfile(data_file_counts) 
    assert test_valid_size > 0

    #####
    # remove duplicates and clean the dataset
    #####

    with open(data_file, 'r') as f:
        lines = f.read().splitlines()
    counts = Counter(lines)
    sorted_counts = sorted(counts.items(), 
                    key=lambda x: (-x[1], revlex(x[0])))
    with open(data_file_counts, 'w') as f:
        for line, count in sorted_counts:
            f.write(f"{count}|{line}\n")


    # in case a bug occur in the generation process
    # we remove some line that contains:
    unwanted_patterns = ["NonElementaryIntegral", 
                         "ComplexInfinity", 
                         "ImaginaryUnit", 
                         "Pi"]
    
    with open(data_file_counts, 'r') as f:
        lines = f.readlines()

    nb_lines = 0
    with open(data_file_counts, 'w') as f:
        for line in lines:
            if not any(pattern in line 
                       for pattern in unwanted_patterns):
                f.write(line)
                nb_lines += 1

    all_indices = np.array([i for i in range(nb_lines)])
    
    assert 2 * test_valid_size < len(all_indices)

    np.random.shuffle(all_indices)

    test_indices = all_indices[:test_valid_size]
    valid_indices = np.sort(all_indices[test_valid_size:2*test_valid_size])
    
    assert len(valid_indices) == test_valid_size
    assert len(test_indices) == test_valid_size


    train_path = data_file + '.train'
    valid_path = data_file + '.valid'
    test_path  = data_file + '.test'
    assert not os.path.isfile(train_path)
    assert not os.path.isfile(valid_path)
    assert not os.path.isfile(test_path)

    f_train = io.open(train_path, mode='w', encoding='utf-8')
    f_valid = io.open(valid_path, mode='w', encoding='utf-8')
    f_test = io.open(test_path, mode='w', encoding='utf-8')

    for i, line in enumerate(lines):
        if i in valid_indices:
            f_valid.write(line)
        elif i in test_indices:
            f_test.write(line)
        else:
            f_train.write(line) 

    f_train.close()
    f_valid.close()
    f_test.close()
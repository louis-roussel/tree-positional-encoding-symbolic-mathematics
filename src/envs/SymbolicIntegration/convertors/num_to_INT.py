from utils.is_int import is_int

def char_num_to_INT(str):
    if is_int(str):  
        str_int=int(str)
        if (str_int)>=0:
            prefix = "INT+"
        else:
            str = str[1:]  
            prefix = "INT-"
        str_int_splitted = " ".join([*str])
         
        return f"{prefix} {str_int_splitted}"
    else:
        return str

def num_to_INT(env):
    def __num_to_INT(line): 
        line_split = line.split("\t")
        x = line_split[0].split("|")[1].split(" ")
        y = line_split[1].split("\n")[0].split(" ")
        nb_eq = line_split[0].split('|')[0]
        x = " ".join(list(map(char_num_to_INT, x)))
        y = " ".join(list(map(char_num_to_INT, y)))
        return f"{nb_eq}|{x}\t{y}\n"
    return __num_to_INT
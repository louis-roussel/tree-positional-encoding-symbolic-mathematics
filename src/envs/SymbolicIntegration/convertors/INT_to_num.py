from utils.is_int import is_int

def list_INT_to_num(l):
    new_list = []
    i=0
    while i<len(l): 
        elem = l[i] 
        if elem == "INT+" or elem =="INT-":
            sign = elem[-1]
            create_int = sign 
            i+=1
            while i<len(l) and is_int(l[i]): 
                create_int+=l[i]
                i+=1
            if len(create_int) == 1:
                raise ValueError("invalid INT")
            else:
                new_list += [str(int(create_int))]
        else: 
            new_list += [elem]
            i+=1
    return new_list

def INT_to_num(env):
    def __INT_to_num(line):
        line_split = line.split("\t")
        nb_eq = line_split[0].split('|')[0]
        x = line_split[0].split("|")[1].split(" ")
        x = list_INT_to_num(x)
        y = line_split[1].split("\n")[0].split(" ")
        y = list_INT_to_num(y)
        x = " ".join(x)
        y = " ".join(y)
        return f"{nb_eq}|{x}\t{y}\n"
    return __INT_to_num
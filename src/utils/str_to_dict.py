def str_to_dict(str):
    l = str.split(",")
    res = {}
    for elem in l:
        key, value = elem.split(":")
        res[key] = int(value)
    return res
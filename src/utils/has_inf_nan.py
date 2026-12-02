import sympy as sp


def has_inf_nan(eq):  
    if eq.has(sp.nan) or eq.has(sp.oo) or eq.has(-sp.oo) or eq.has(sp.zoo):
        return True
    return False
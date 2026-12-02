
import sympy as sp
import random
from sympy.integrals.risch import NonElementaryIntegral
from utils.timeout import timeout
from utils.has_inf_nan import has_inf_nan 
INTEGRAL_FUNC = {sp.erf, sp.erfc, sp.erfi, sp.erfinv, sp.erfcinv, sp.expint, sp.Ei, sp.li, sp.Li, sp.Si, sp.Ci, sp.Shi, sp.Chi, sp.fresnelc, sp.fresnels}


@timeout(5)
def prim_bwd(env, simplify=True):
    try:
        eq = env.tree_handler.generate_tree()  
        eq = env.tree_handler.tree_to_sympy(eq) # can crash if you generates 1/t-t 
        
        if simplify:
            if random.randint(0, 1) == 0:
                eq = sp.simplify(eq)
        diff_eq = sp.diff(eq, env.vocab.time_variable) 
        if simplify:
            if random.randint(0, 1) == 0:
                diff_eq = sp.simplify(diff_eq) 
        
        if sp.diff(diff_eq, env.vocab.time_variable)==0 or has_inf_nan(eq) or has_inf_nan(diff_eq):
            return None
        if eq.has(sp.Piecewise) or  diff_eq.has(sp.Piecewise) or isinstance(eq, NonElementaryIntegral) or isinstance(diff_eq, NonElementaryIntegral):
            return None
        if any(op.func in INTEGRAL_FUNC for op in sp.preorder_traversal(eq)):
            return None
        if any(op.func in INTEGRAL_FUNC for op in sp.preorder_traversal(diff_eq)):
            return None
        eq = env.tree_handler.sympy_to_tree(eq)  
        diff_eq = env.tree_handler.sympy_to_tree(diff_eq)
        eq = env.tree_handler.tree_to_prefix(eq) 
        diff_eq = env.tree_handler.tree_to_prefix(diff_eq) 

        if env.max_len_generation > 0 and (len(diff_eq) > env.max_len_generation or len(eq) > env.max_len_generation):
            return None 
        return (" ".join(diff_eq), " ".join(eq))
    except:
        return None
    



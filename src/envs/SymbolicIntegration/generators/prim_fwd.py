from utils.timeout import timeout
import sympy as sp 
from sympy.integrals.risch import NonElementaryIntegral
from utils.has_inf_nan import has_inf_nan
import random
INTEGRAL_FUNC = { 
                sp.RootSum, 
                sp.erf,
                sp.erfc,
                sp.erfi, 
                sp.erfinv, 
                sp.erfcinv, 
                sp.expint, 
                sp.Ei, 
                sp.li, 
                sp.Li, 
                sp.Si, 
                sp.Ci, 
                sp.Shi, 
                sp.Chi, 
                sp.fresnelc, 
                sp.fresnels
            }



@timeout(8)
def prim_fwd(env, simplify=True):
    try:
        eq_f = env.tree_handler.generate_tree()   
        eq_f = env.tree_handler.tree_to_sympy(eq_f)
        if simplify :
            eq_f = sp.simplify(eq_f, rational=False)
        t = env.vocab.time_variable
        # skip constant expressions
        if  sp.diff(eq_f, t) == 0:
            return None
    
        eq_F = sp.integrate(eq_f, t, risch=True)
        
        if isinstance(eq_F, NonElementaryIntegral):
            return None

        eq_F = eq_F.doit()
        if sp.diff(eq_F, t) == 0:
            return None

        if has_inf_nan(eq_F) or isinstance(eq_F, NonElementaryIntegral)  or eq_F.has(sp.Piecewise):
            return None

        
        if eq_F.has(sp.Integral):
            return None
        
        if any(op.func in INTEGRAL_FUNC for op in sp.preorder_traversal(eq_F)):
            return None
    
        # skip invalid expressions
        if has_inf_nan(eq_F) or has_inf_nan(eq_f): 
            return None

        # convert back to prefix
        eq_f = env.tree_handler.sympy_to_tree(eq_f) 
        eq_F = env.tree_handler.sympy_to_tree(eq_F)
        
        eq_f = env.tree_handler.tree_to_prefix(eq_f)
        eq_F = env.tree_handler.tree_to_prefix(eq_F)
        if env.max_len_generation > 0 and (len(eq_f) > env.max_len_generation or len(eq_F) > env.max_len_generation):
            return None
        return (" ".join(eq_f), " ".join(eq_F))
    except:   
        return None
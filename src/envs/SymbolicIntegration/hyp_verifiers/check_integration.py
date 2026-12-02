import sympy as sp
from utils.simplify_timeout import simplify_timeout
from utils.timeout import TimeoutError
from envs.SymbolicIntegration.convertors.INT_to_num import list_INT_to_num
from utils.timeout import timeout

@timeout(3)
def check_sympy_timeout(env, input, hyp, expected):
    hyp_tree = env.tree_handler.prefix_to_tree(hyp) 
    hyp_sympy = env.tree_handler.tree_to_sympy(hyp_tree)   
    input_sympy = env.tree_handler.tree_to_sympy(
                        env.tree_handler.prefix_to_tree(input)
                    )  
    t = env.vocab.time_variable 
    valid = simplify_timeout(sp.diff(hyp_sympy,t)-input_sympy) == 0  
    hyp_sympy = hyp_sympy.subs(t, sp.Symbol("x"))
    return (hyp_sympy, valid)

  
def check_integration(env):
    """
    Input: tuple (f', f_hat, f)
    We check that f_hat' - f' = 0
    """
    def __check_integration(input, hyp, expected): 
        try:
            input = list_INT_to_num(input)
            hyp = list_INT_to_num(hyp)
            expected = list_INT_to_num(expected)    
            
            input =  ["t" if elem=="x" else elem for elem in input]  
            hyp =  ["t" if elem=="x" else elem for elem in hyp] 
            expected =  ["t" if elem=="x" else elem for elem in expected]
 
            return check_sympy_timeout(env,input, hyp, expected)
        except TimeoutError:
            return ("TIMEOUT", None)
        except:  
            return ("INVALID", None)
            
    return __check_integration
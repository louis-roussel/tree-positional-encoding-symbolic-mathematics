from utils.timeout import timeout
import sympy as sp

def simplify(f, timeout_sec): 
    assert timeout_sec > 0
    @timeout(timeout_sec)
    def _simplify(f):
        return sp.simplify(f) 
         
    return _simplify(f)


@timeout(3)
def simplify_timeout(f):
    return sp.simplify(f)
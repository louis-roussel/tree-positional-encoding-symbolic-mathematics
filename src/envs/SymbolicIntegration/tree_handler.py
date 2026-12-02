import random
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from utils.is_int import is_int
from collections import OrderedDict

class Node():
    def __init__(self, val=None, sub_nodes=[], is_leaf=False):
        self.value = val
        self.sub_nodes = sub_nodes
        self.is_leaf = is_leaf

    def __repr__(self):
        return str((self.value, self.sub_nodes)) 


def print_tree_indented(tree, level=0):
    if tree.is_leaf: 
        print('  ' * level + str(tree.value))
        return 
    print('  ' * (level-1) + ('|--' if level else '') + str(tree.value))
    for i in range(len(tree.sub_nodes)):
        print_tree_indented(tree.sub_nodes[i], level+1) 
 
class TreeHandler():
    def __init__(self, vocab, min_ops=1, max_ops=15):  
        self.vocab = vocab
        self.empty_nodes = [] 
        self.current_nb_ops = 0
        assert min_ops > 0
        assert max_ops > 0
        self.min_ops = min_ops
        self.max_ops = max_ops 
        

    def generate_random_node(self):
        node_to_expand = random.choices(self.empty_nodes, k=1)[0]
        self.empty_nodes.remove(node_to_expand)
        self.fill_node_with_operator(node_to_expand) 
        

    def generate_tree(self): 
        eq = Node()
        nb_ops = random.randint(self.min_ops, self.max_ops) 
        self.fill_node_with_operator(eq) 
        
        while self.current_nb_ops < nb_ops:
            self.generate_random_node() 

        # we fill the leaves (i.e. remaining nodes in empty_nodes)  
        for leaf in self.empty_nodes:
            self.fill_node_with_leaf(leaf)

        self.empty_nodes = [] 
        self.current_nb_ops = 0
        eq = self.reindex_fn_coeffs(eq)
        return eq
    
    def fill_node_with_leaf(self, node):
        leaf =  self.get_leaf().string_repr
        if leaf == "INT":
            leaf = str(random.randint(self.vocab.INT_range[0],
                                  self.vocab.INT_range[1]))
        node.value = leaf
        node.is_leaf = True


    def fill_node_with_operator(self, node):
        token =  self.get_operator()
        op, arity = token.string_repr, token.arity
        sub_nodes = [Node() for _ in range(arity)]
        node.value = op
        node.sub_nodes = sub_nodes

        self.current_nb_ops += 1
        self.empty_nodes += sub_nodes

    def get_operator(self):
        return random.choices(self.vocab.ops, weights=self.vocab.ops_probas, k=1)[0]
    
    def get_leaf(self):
        return random.choices(self.vocab.leaves, weights=self.vocab.leaves_probas, k=1)[0]

    def tree_to_infix(self, tree): 
        res = self._tree_to_infix(tree) 
        return "".join(res)

    def _tree_to_infix(self, current_node):
        res = [] 
        if current_node.is_leaf or len(current_node.sub_nodes) == 0: 
            res = ["("] + [current_node.value] + [")"]  
        else :
            if len(current_node.sub_nodes) == 1: 
                res = [self.vocab.get_token(current_node.value).infix_repr]
                res += ["("]
                res += self._tree_to_infix(current_node.sub_nodes[0])  
                if current_node.value == "Integral" or current_node.value=="Derivative":
                    res +=[",t"]
                res += [")"]
            else: 
                res = ["("] 
                for i in range(len(current_node.sub_nodes)-1):
                    res += self._tree_to_infix(current_node.sub_nodes[i])  
                    res += [self.vocab.get_token(current_node.value).infix_repr]
                res += self._tree_to_infix(current_node.sub_nodes[-1])  
                res += [")"]
        return res
    
    def infix_to_sympy(self, eq):
        return parse_expr(eq, local_dict=self.vocab.local_dict_sympy)

    def tree_to_sympy(self, tree):
        infix = self.tree_to_infix(tree)
        return self.infix_to_sympy(infix)

    def sympy_to_tree(self, eq): 
        if is_int(eq):
            return Node(str(eq), [])
        return self._sympy_to_tree(eq, Node())

    def _sympy_to_tree(self, eq, tree=Node()): 
        arity = len(eq.args)
        if isinstance(eq, sp.Symbol):
            tree.value =  str(eq)
        elif isinstance(eq, sp.Integer):
            tree.value =  str(eq) 
        elif isinstance(eq, sp.Rational):
            tree.value = "Div"
            tree.sub_nodes = [Node(str(eq.p), is_leaf=True), Node(str(eq.q), is_leaf=True)]
            return tree
        else :
            tree.value = eq.func.__name__ 
        if tree.value == "Integral":
            nb_iterated_int = arity - 1 #arity = nb_der or int 
            tree.sub_nodes = [Node()]
            to_append = tree.sub_nodes[0]
            for _ in range(nb_iterated_int-1):
                to_append.value = eq.func.__name__
                to_append.sub_nodes = [Node()]
                to_append = to_append.sub_nodes[0]
            self._sympy_to_tree(eq.args[0], to_append) 

        elif tree.value=="Derivative" :
            _, nb_iterated_der = eq.args[1] 
            tree.sub_nodes = [Node()]
            to_append = tree.sub_nodes[0]
            for _ in range(nb_iterated_der-1):
                to_append.value = eq.func.__name__
                to_append.sub_nodes = [Node()]
                to_append = to_append.sub_nodes[0]
            self._sympy_to_tree(eq.args[0], to_append)

        else:  
            if isinstance(eq, sp.Function): # tan, sin, log, x(t), ...
                # x(t) is an instance of sp.Function
                # we remove 1 for the arity since 
                # eq.args is equalt to (t,) and we will remove it from the tree
                if self.vocab.time_functions_dict.get(tree.value):
                    arity -= 1
            tree.sub_nodes = [Node() for _ in range(arity)]

            for i in range(arity):
                self._sympy_to_tree(eq.args[i],tree.sub_nodes[i]) 

        return tree

    def tree_to_prefix(self, current_node):
        arity = len(current_node.sub_nodes)
        if arity > 1:
            res = [current_node.value for _ in range(arity-1)]
        else:
            res = [current_node.value]
        for i in range(arity):
            res += self.tree_to_prefix(current_node.sub_nodes[i])  
        return res

    def prefix_to_tree(self,eq):
        if type(eq)==str:  
            eq = eq.split(" ")
        assert type(eq)==list
 
        if len(eq)==1:
            eq = parse_expr(eq[0], local_dict=self.vocab.local_dict_sympy)
            return self.sympy_to_tree(eq)
        else:
            self.empty_nodes = []
            tree = self._prefix_to_tree(eq)
            self.empty_nodes = []
            return tree

    def _prefix_to_tree(self, eq):
        tree = Node()
        token = self.vocab.get_token(eq[0])
        assert token.arity, "The equation (prefix notation) must start with an operator"
        arity = token.arity
        sub_nodes = [Node() for _ in range(arity)]
        tree.value = token.string_repr
        # the order (sub_nodes then empty_nodes) is important 
        self.empty_nodes = sub_nodes + self.empty_nodes 
        tree.sub_nodes = sub_nodes

        i=1
        while len(self.empty_nodes) != 0:
            node_to_update = self.empty_nodes[0]  
            token = self.vocab.get_token(eq[i]) 
            if token.arity:
                arity = token.arity
                sub_nodes = [Node() for _ in range(arity)]
            else:
                sub_nodes = []
            node_to_update.value = token.string_repr
            node_to_update.sub_nodes = sub_nodes
            self.empty_nodes.remove(node_to_update)
            self.empty_nodes = sub_nodes + self.empty_nodes #ordre important
            i+=1 
         
        assert i == len(eq), "Problem like: add x y x"
        return tree

    def infix_to_prefix(self, eq): 
        sympy = self.infix_to_sympy(eq) 
        tree = self.sympy_to_tree(sympy)
        prefix = self.tree_to_prefix(tree)
        return prefix

    def count_fn_coeffs(self, tree, fn_set=OrderedDict(), coeffs_set=OrderedDict()): 
        if len(tree.sub_nodes) == 0:
            if tree.value in self.vocab.time_functions_dict:
                fn_set[tree.value] = fn_set.get(tree.value, 0) + 1 

            elif tree.value in self.vocab.coeffs_dict :
                coeffs_set[tree.value] = coeffs_set.get(tree.value, 0) + 1 
                
            return fn_set, coeffs_set
        else:
            for i in range(len(tree.sub_nodes)):
                sub_tree = tree.sub_nodes[i]
                fn_set, coeffs_set = self.count_fn_coeffs(sub_tree, fn_set, coeffs_set)
            return fn_set, coeffs_set

        
    def substitute_in_tree(self, tree, subs_dict):  
        if subs_dict.get(tree.value):
            tree.value = subs_dict.get(tree.value)

        if len(tree.sub_nodes) == 0:
            return tree
        
        else:
            for i in range(len(tree.sub_nodes)):
                sub_tree = tree.sub_nodes[i]
                self.substitute_in_tree(sub_tree, subs_dict)
            return tree

    def reindex_fn_coeffs(self, tree):
        fn_set,coeffs_set = self.count_fn_coeffs(tree, fn_set=OrderedDict(), coeffs_set=OrderedDict())
        
        fn_set = sorted(fn_set.items(), key=lambda x:x[1], reverse=True)
        coeffs_set = sorted(coeffs_set.items(), key=lambda x:x[1], reverse=True)
        
        substitution_fn = {e[0]: self.vocab.time_functions[i].string_repr for i,e in enumerate(fn_set)}
        substitution_coeffs = {e[0]: self.vocab.coeffs[i].string_repr for i,e in enumerate(coeffs_set)}

        tree = self.substitute_in_tree(tree,substitution_fn)
        tree = self.substitute_in_tree(tree,substitution_coeffs)
        return tree

####################
# tree conversion 
####################

def num_tree_to_INT_tree(tree):
    if is_int(tree.value):
        number = int(tree.value)
        int_list = list(str(number))
        if number < 0:
            int_list = ["INT-", *int_list[1:]] 
            #we remove - in int_list
        else:
            int_list = ["INT+", *int_list]
        # example: [INT-,1,2,3]

        sub_nodes = []
        for elem in reversed(int_list):
            current_node = Node(elem, sub_nodes)
            sub_nodes = [current_node]

        return current_node
    elif len(tree.sub_nodes)==0:
        return tree
       
    else: 
        new_sub_nodes = [num_tree_to_INT_tree(
                tree.sub_nodes[i]) for i in range(
            len(tree.sub_nodes))]
    return Node(tree.value, new_sub_nodes) 


################################
# tree utils
#################################
def tree_height(tree, env, height=1):  
    if len(tree.sub_nodes) == 0:
        return height
    else:
        heights = [tree_height(tree.sub_nodes[i], env, height+1) for i in range(len(tree.sub_nodes))]
        return max(heights)

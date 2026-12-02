import torch
from functools import lru_cache



# Node class for the binary tree
# Node class for the binary tree
class Node:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None
    def __repr__(self): # only used for printing
        if self.left is None and self.right is None:
            return str(self.value)
        return f"{self.value}({self.left},{self.right})"

def is_int(token):
    # Check if the token is an integer (including negative integers)
    try:
        int(token)
        return True
    except ValueError:
        return False
 
## Functions for precomputing the positional embeddings ##

# take current encoding and expand the depth by one level based on branching factor n
def push_down(current_encoding, child_index, n=2):
    if child_index >= n:
        raise ValueError("child_index out of range for n={}".format(n))
    one_hot = [0] * n
    one_hot[child_index] = 1
    new_encoding = one_hot + current_encoding[: len(current_encoding) - n]
    return new_encoding



# computed once and shared by the encoder and the decoder (about 13 GB for n=2, k=25): the positions
# are constants, only read by TreePositionalEmbedding
@lru_cache(maxsize=None)
def precompute_all_positions(n=2, k=25):
    d_model = n * k
    positions = []
    datatype = torch.float

    # root
    current_level = torch.zeros((1, d_model), dtype=datatype)
    positions.append(current_level)

    for L in range(1, k + 1):
        num_paths = 2**L
        # tansor for level "L"
        next_level = torch.empty((num_paths, d_model), dtype=datatype)
        
        # 1. Fill with the last layer 
        # copy each row n times
        prev_shifted = positions[L-1].repeat_interleave(n, dim=0)
        
        # "Push Down": shift to the right
        next_level[:, n:] = prev_shifted[:, :-n]
        
        # 2. Insert One-Hot at the begining
        # Pattern: [1,0], [0,1], [1,0], [0,1]...
        one_hot = torch.eye(n, dtype=datatype).repeat(2**(L-1), 1)
        next_level[:, :n] = one_hot
        
        positions.append(next_level) 
        
    return positions



def path_to_index(path):
    """
    Convert a tuple representing a path (e.g. (0,1,0)) to an integer by interpreting it as a binary number.
    The first element is the most-significant bit.
    """
    idx = 0
    for bit in path:
        idx = (idx << 1) | bit
        # 1) idx = (0 << 1) | ()  CRASH
        # 2) idx = (0 << 1) | (0,)
    return idx

def get_prefix_data_with_paths(expr, partial_tree=True):
    """
    Given an expression (a list of tokens), parse it into a tree and traverse it in prefix order.
    For each node, return its token and its path as a tuple (with the root being ()).
    Returns:
      - token_list: list of tokens in prefix order.
      - path_list: list of corresponding paths.
    """

    tree = parse_prefix(expr, partial_tree=partial_tree)
    token_list = []
    path_list = []
    def traverse(node, path):
        if node is None:
            return
        token_list.append(node.value)
        path_list.append(path)
        traverse(node.left, path + (0,))
        traverse(node.right, path + (1,))
    traverse(tree, ())
    return token_list, path_list


#####################################
 

def parse_prefix(tokens, partial_tree=False): # Renamed for clarity
    # take a prefix notation and return its tree structure (recursively calls from root node)
    # If partial is True, it allows for incomplete trees (needed for greedy decoding).
    idx = 0
    def _parse():
        nonlocal idx
        # If we run out of tokens while expecting a node, it means the tree is partial.
        # So we return None, representing a missing node.
        if idx >= len(tokens):
            if partial_tree:
                return None
            # Raise error if we expect a full tree
            raise ValueError("Incomplete prefix expression.")

        token = tokens[idx]
        idx += 1
        node = Node(token)

        # Operator arities (no changes needed)
        unary_ops = {'[CLS]', 'ln', 'log', 'exp', 'abs', 'sqrt', 'Complex', 'Re', 'sign',
                     'sin', 'cos', 'tan', 'cot', 'sec', 'csc',
                     'sinh', 'cosh', 'tanh', 'coth', 'sech', 'csch',
                     'acos', 'asin', 'atan', 'acot', 'asec', 'acsc',
                     'acosh', 'asinh', 'atanh', 'acoth', 'asech', 'acsch'}
        binary_ops = {'Add', 'Sub', 'Mul', 'Div', 'Pow'}

        if is_int(token):
            if idx < len(tokens) and is_int(tokens[idx]):
                node.left = _parse()
                node.right = None
            else:
                node.left = node.right = None
        

        elif token == 'INT+' or token == 'INT-':
            node.right = None
            node.left = _parse()

        elif token in unary_ops or token.endswith('_1'):
            node.left = _parse()
            node.right = None
        elif token in binary_ops or token.endswith('_2'):
            node.left = _parse()
            node.right = _parse()
        else:
            node.left = node.right = None

        return node

    # Start the parsing process
    root = _parse()

    if idx != len(tokens) and not partial_tree:
        raise ValueError("This is expected for partial trees, not an error.")

    return root
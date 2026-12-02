import torch
from torch.nn.utils.rnn import pad_sequence

import sympy as sp
from typing import List
from utils.is_int import is_int

class Token():
    def __init__(self, string_repr, arity=None, sympy_repr = None, proba=None, infix_repr=None):
        self.string_repr = string_repr 
        self.infix_repr = infix_repr
        if infix_repr is None:
            self.infix_repr = self.string_repr
        self.sympy_repr = sympy_repr
        self.arity = arity
        if proba == None: # hack for .get dictionnaries
            self.proba = 0
        else:
            self.proba = proba
    def __repr__(self):
        return f"(string_repr:{self.string_repr}, \
                infix_repr:{self.infix_repr}, \
                sympy_repr:{self.sympy_repr}, \
                arity:{self.arity}, \
                proba:{self.proba})"

    def __str__(self):
        return f"(string_repr:{self.string_repr}, \
                infix_repr:{self.infix_repr}, \
                sympy_repr:{self.sympy_repr}, \
                arity:{self.arity}, \
                proba:{self.proba})"



class Vocab():
    def __init__(self, digits_range=(0,9), ops_probas={}, leaves_probas={}, INT_range=(-5,5)): 
        # dict_probas is obtained from the string 
        # "add:10,sub:5,mul:10,div:5,derivative:5,integral:5"
        # same for leaves

        self.INT_range = INT_range
        self.ops_probas_dict = ops_probas
        self.leaves_probas_dict = leaves_probas

        self.special_tokens = [
            Token("<s>"),
            Token("</s>"),
            Token("<pad>"),
            Token("("),
            Token(")"), 
            Token(","),
            Token('INT+', arity=1), 
            Token('INT-', arity=1),
        ]

        self.digits = [
            Token("Exp1", infix_repr="e", sympy_repr=sp.E, arity=0),
            Token("Pi", infix_repr="Pi", sympy_repr=sp.pi, arity=0),
            Token("ImaginaryUnit", infix_repr="ImaginaryUnit", sympy_repr=sp.I, arity=0),
            ] + [
            Token(str(i), arity=1) for i in range(digits_range[0], digits_range[1]+1)
            ]

        self.bin_ops = [
            Token("Add", infix_repr="+", arity=2, proba=ops_probas.get("Add")),
            Token("Sub", infix_repr="-", arity=2, proba=ops_probas.get("Sub")),
            Token("Mul", infix_repr="*", arity=2, proba=ops_probas.get("Mul")),
            Token("Div", infix_repr="/", arity=2, proba=ops_probas.get("Div")),
            Token("Pow", infix_repr="**", arity=2, proba=ops_probas.get("Pow")),  
            Token("+", infix_repr="+", arity=2),
            Token("-", infix_repr="-", arity=2),
            Token("*", infix_repr="*", arity=2),
            Token("/", infix_repr="/", arity=2),
            Token("**", infix_repr="**", arity=2), 
        ] 
        
        self.bin_ops_probas = list(map(lambda x : x.proba, self.bin_ops))

        self.una_ops = [
            # Trigonometric Functions
            Token("sin", infix_repr="sin", arity=1, proba=ops_probas.get("sin")),         
            Token("cos", infix_repr="cos", arity=1, proba=ops_probas.get("cos")),         
            Token("tan", infix_repr="tan", arity=1, proba=ops_probas.get("tan")),         
            Token("cot", infix_repr="cot", arity=1, proba=ops_probas.get("cot")),     
            Token("sec", infix_repr="sec", arity=1, proba=ops_probas.get("sec")),         
            Token("csc", infix_repr="csc", arity=1, proba=ops_probas.get("csc")),         
 
            # Trigonometric Inverses
            Token("asin", infix_repr="asin", arity=1, proba=ops_probas.get("asin")),         
            Token("acos", infix_repr="acos", arity=1, proba=ops_probas.get("acos")),         
            Token("atan", infix_repr="atan", arity=1, proba=ops_probas.get("atan")),         
            Token("acot", infix_repr="acot", arity=1, proba=ops_probas.get("acot")),     
            Token("asec", infix_repr="asec", arity=1, proba=ops_probas.get("asec")),         
            Token("acsc", infix_repr="acsc", arity=1, proba=ops_probas.get("acsc")),          
                
            # Hyperbolic Functions
            Token("sinh", infix_repr="sinh", arity=1, proba=ops_probas.get("sinh")),         
            Token("cosh", infix_repr="cosh", arity=1, proba=ops_probas.get("cosh")),         
            Token("tanh", infix_repr="tanh", arity=1, proba=ops_probas.get("tanh")),         
            Token("coth", infix_repr="coth", arity=1, proba=ops_probas.get("coth")),     
            Token("sech", infix_repr="sech", arity=1, proba=ops_probas.get("sech")),         
            Token("csch", infix_repr="csch", arity=1, proba=ops_probas.get("csch")),      
                 
            # Hyperbolic Inverses
            Token("asinh", infix_repr="asinh", arity=1, proba=ops_probas.get("asinh")),         
            Token("acosh", infix_repr="acosh", arity=1, proba=ops_probas.get("acosh")),         
            Token("atanh", infix_repr="atanh", arity=1, proba=ops_probas.get("atanh")),         
            Token("acoth", infix_repr="acoth", arity=1, proba=ops_probas.get("acoth")),     
            Token("asech", infix_repr="asech", arity=1, proba=ops_probas.get("asech")),         
            Token("acsch", infix_repr="acsch", arity=1, proba=ops_probas.get("acsch")),      
            

            Token("exp", infix_repr="exp", arity=1, proba=ops_probas.get("exp")),
            Token("sqrt", infix_repr="sqrt", arity=1, proba=ops_probas.get("sqrt")),
            Token("abs", infix_repr="abs", arity=1, proba=ops_probas.get("abs")),
            Token("log", infix_repr="log", arity=1, proba=ops_probas.get("log")),
            Token("Integral", arity=1, proba=ops_probas.get("Integral")),
            Token("Derivative", arity=1, proba=ops_probas.get("Derivative")),

            Token("sign", arity=1, proba=ops_probas.get("sign")),
        ]
        
        self.una_ops_probas = list(map(lambda x : x.proba, self.una_ops))

        self.ops = self.bin_ops + self.una_ops
        self.ops_probas = self.bin_ops_probas + self.una_ops_probas

        #/!\ used in dataset to count the number of operators
        self.ops_dict = {elem.string_repr: elem for elem in self.ops}


        self.time_variable = sp.Symbol('t', real=True, nonzero=True)
        

        self.time_functions = [ 
            Token('x', sympy_repr=sp.Function('x', real=True, nonzero=True)(self.time_variable),
                        proba=leaves_probas.get("x")),
            Token('y', sympy_repr=sp.Function('y', real=True, nonzero=True)(self.time_variable), 
                        proba=leaves_probas.get("y")),
            Token('z', sympy_repr=sp.Function('z', real=True, nonzero=True)(self.time_variable), 
                        proba=leaves_probas.get("z")),
            Token('w', sympy_repr=sp.Function('w', real=True, nonzero=True)(self.time_variable), 
                        proba=leaves_probas.get("w")),
            Token('u', sympy_repr=sp.Function('u', real=True, nonzero=True)(self.time_variable), 
                        proba=leaves_probas.get("u"))
        ]
        self.time_elements = [
            Token("t", sympy_repr=self.time_variable, proba=leaves_probas.get("t"))
        ] + self.time_functions
        
        self.time_functions_dict = {elem.string_repr: elem for elem in self.time_functions}
        self.time_elements_dict = {elem.string_repr: elem for elem in self.time_elements}

        self.coeffs = [ 
            #coeffs a0 -> a9
            Token(f"a{i}", 
                    sympy_repr=sp.Symbol(f"a{i}", real=True), 
                    proba=leaves_probas.get(f"a{i}")) 
                for i in range(10)
        ]
        self.coeffs_dict = {elem.string_repr: elem for elem in self.coeffs}
        
        self.leaves = self.coeffs + self.time_elements + [
            Token(str("INT"), proba=leaves_probas.get("INT"))]

        

        self.leaves_probas = list(map(lambda x : x.proba, self.leaves))
         
        self.tokens = {elem.string_repr: elem for elem in self.special_tokens +
                                                  self.time_elements + 
                                                  self.bin_ops +
                                                  self.una_ops + 
                                                  self.leaves + 
                                                  self.digits }
        self.local_dict_sympy = {token.string_repr: token.sympy_repr 
                                 for token in self.leaves }
        self.local_dict_sympy['t'] = self.time_variable

        self.words = [key for key in self.tokens]
        self.id2word = {i: s for i, s in enumerate(self.words)}
        self.word2id = {s: i for i, s in self.id2word.items()}
 

    def get_token(self, str):
        if is_int(str):
            return Token(str)
        else:
            return self.tokens[str]


    def pad_batch(self, batch):
        PAD_IDX = self.word2id["<pad>"]
        src_batch, tgt_batch = [], []
        for src_sample, tgt_sample in batch:
            src_batch.append(self.text_to_tensor(src_sample))
            tgt_batch.append(self.text_to_tensor(tgt_sample))

        src_batch = pad_sequence(src_batch, padding_value=PAD_IDX)
        tgt_batch = pad_sequence(tgt_batch, padding_value=PAD_IDX)
        return src_batch, tgt_batch


    def tokenizer(self, string_input):
        return string_input.split()

    def numericalization(self, tokenized_input): 
        return [self.word2id[x] for x in tokenized_input]
    
    def de_numericalization(self, numericalized_input): 
        return [self.id2word[x] for x in numericalized_input]

    def tensor_transform(self, token_ids: List[int]):
        BOS_IDX = self.word2id["<s>"]
        EOS_IDX = self.word2id["</s>"]
        return torch.cat((torch.tensor([BOS_IDX]), 
                      torch.tensor(token_ids), 
                      torch.tensor([EOS_IDX])))
    
    def undo_tensor_transform(self, transformed_tensor):
        """
        input : tensor([ 0, 14,  8,  6, 71, 70,  1,  2,  2,  2])
        output : ['Add', 't', 'INT+', '3', '2']
        """
        tokens_list = transformed_tensor 
        tokens_list = [self.id2word[x] for x in tokens_list.tolist()]
        tokens_list = [i for i in tokens_list if i != "<pad>"]
        if tokens_list[-1] == "</s>":
            tokens_list = tokens_list[1:-1]
        else:
            tokens_list = tokens_list[1:]
        return tokens_list
    
    def list_to_tensor(self, list_input):
        """
        list_input : ['Add', 't', 'INT+','3','2'] 
        """
        return self.tensor_transform(
                    self.numericalization(
                        list_input
                    )
                )

    def text_to_tensor(self, string_input):
        return self.tensor_transform(
                    self.numericalization(
                        self.tokenizer(string_input)
                    )
                )

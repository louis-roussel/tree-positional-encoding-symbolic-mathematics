from utils.str_to_dict import str_to_dict

from envs.SymbolicIntegration.dataset import MyDataset
from envs.SymbolicIntegration.generators.prim_bwd import prim_bwd
from envs.SymbolicIntegration.generators.prim_fwd import prim_fwd

from envs.SymbolicIntegration.vocab import Vocab
from envs.SymbolicIntegration.tree_handler import TreeHandler

from envs.SymbolicIntegration.hyp_verifiers.check_integration import check_integration

from envs.SymbolicIntegration.convertors.num_to_INT import num_to_INT
from envs.SymbolicIntegration.convertors.INT_to_num import INT_to_num
from envs.SymbolicIntegration.convertors.prefix_INT_clean_and_remove_to_deep_to_long import prefix_INT_clean_and_remove_to_deep_to_long


class SymbolicIntegrationEnv():
    def __init__(self, params):
        assert params.min_digits is not None
        assert params.max_digits is not None
        self.params = params

        self.digits_range = tuple((params.min_digits, params.max_digits))
        assert len(self.digits_range)==2


        self.max_len_generation = params.max_len

        if params.task == "data_gen":
            assert params.ops_probas
            assert params.leaves_probas
            self.vocab = Vocab(digits_range=self.digits_range,
                                ops_probas=str_to_dict(params.ops_probas),
                                leaves_probas=str_to_dict(params.leaves_probas),
                                INT_range=(params.min_INT,params.max_INT))
            self.tree_handler = TreeHandler(self.vocab, min_ops=params.min_ops, max_ops=params.max_ops)

        else:
            self.vocab = Vocab(digits_range=(self.digits_range))
            self.tree_handler = TreeHandler(self.vocab, min_ops=params.min_ops, max_ops=params.max_ops)

    def generate(self, generator_name):
        """
        input : generator name
        output : result of the generator : tuple (x,y)
        """
        gens = {
            "prim_bwd": prim_bwd,
            "prim_fwd": prim_fwd,
        }
        gen = gens[generator_name]
        return gen(self)

    def get_hyp_verifier(self, verifier_name):
        """

        """
        verifiers = {
            "check_integration": check_integration,
        }
        verifier = verifiers[verifier_name]
        return verifier(self)

    def get_convertor(self, convertor_name):
        """

        """
        convertors = {
            "num_to_INT": num_to_INT,
            "INT_to_num": INT_to_num,
            "prefix_INT_clean_and_remove_to_deep_to_long": prefix_INT_clean_and_remove_to_deep_to_long,
        }
        convertor = convertors[convertor_name]
        return convertor(self)


    def get_dataset(self,
                    data_path,
                    train=False,
                    start_line=1,
                    end_line=-1):
        return MyDataset(self.vocab,
                         data_path,
                         train,
                         start_line=start_line,
                         end_line=end_line)

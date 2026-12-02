
from envs.SymbolicIntegration.convertors.INT_to_num import list_INT_to_num
from envs.SymbolicIntegration.tree_handler import num_tree_to_INT_tree,tree_height

def prefix_INT_clean_and_remove_to_deep_to_long(env):
    def __prefix_INT_clean_and_remove_to_deep_to_long(line): 
        line_split = line.split("\t")
        input = line_split[0].split("|")[1].split(" ")
        output = line_split[1].split("\n")[0].split(" ")
        try: #tokens like AccumulationBounds can be in the dataset
            input_tree = env.tree_handler.prefix_to_tree(
                list_INT_to_num(input))
            input_tree = num_tree_to_INT_tree(input_tree)
            output_tree = env.tree_handler.prefix_to_tree(
                list_INT_to_num(output))
            output_tree = num_tree_to_INT_tree(output_tree)
        
            
            input_height = tree_height(input_tree,
                                            env,
                                            height=0)
            output_height = tree_height(output_tree,
                                            env,
                                            height=0)


            if input_height > 25 or output_height > 25:
                return ""
            elif len(input) > 500 or len(output) > 500:
                return ""
            else:
                return line
        except:
            return ""
    return __prefix_INT_clean_and_remove_to_deep_to_long
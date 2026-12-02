"""
Tables 2 and 11: depth of the expression trees of the test set of FWD-BWD and of the additive
compositionality datasets (input f' and output f; mean, max, min).

    python analysis/tree_depths.py

The depth is the number of edges from the root to the deepest leaf, on the tree of the expression with
its integers as single leaves (13 is one leaf, not INT+ 1 3).
"""
import sys

from results import DATASETS_DIR, SRC_DIR

sys.path.insert(0, str(SRC_DIR))
from envs.get_env import get_env  # noqa: E402
from envs.SymbolicIntegration.convertors.INT_to_num import list_INT_to_num  # noqa: E402
from envs.SymbolicIntegration.tree_handler import tree_height  # noqa: E402
from main import create_parser  # noqa: E402

params = create_parser().parse_args(["--env_name", "SymbolicIntegration"])
env = get_env(params)


def depth(prefix):
    tree = env.tree_handler.prefix_to_tree(list_INT_to_num(prefix.split(" ")))
    return tree_height(tree, env, height=0)


def depths(path):
    inputs, outputs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            f_prime, f_ = line.rstrip("\n").split("|", 1)[1].split("\t")
            inputs.append(depth(f_prime))
            outputs.append(depth(f_))
    return inputs, outputs


def row(name, values):
    return f"  {name:8s} mean {sum(values) / len(values):5.2f}   max {max(values):3d}   min {min(values):3d}"


if __name__ == "__main__":
    print("Table 2: Test_fwd_bwd")
    inputs, outputs = depths(DATASETS_DIR / "fwd_bwd" / "data.test")
    print(row("input", inputs))
    print(row("output", outputs))

    print("Table 11: additive compositionality datasets")
    for k in [1, 2, 3, 4]:
        inputs, outputs = depths(DATASETS_DIR / "compositionality" / f"data.compositionality_k_{k}")
        print(f" k={k}")
        print(row("input", inputs))
        print(row("output", outputs))

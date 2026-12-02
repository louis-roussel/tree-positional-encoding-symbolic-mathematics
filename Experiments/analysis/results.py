"""
Reads the trained models and the evaluations written by train.sh and eval.sh.

    $RESULTS_DIR/train_<dataset>/<model>_<size>_<epochs>ep/run_<run>/
        train.log, best_model.pt, eval_on_<test set>/eval_test_check_integration.greedy_eval, ...

RESULTS_DIR and DATASETS_DIR default to ../results and ../datasets, as in config.sh.
"""
import os
import re
from pathlib import Path

import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", EXPERIMENTS_DIR / "results"))
DATASETS_DIR = Path(os.environ.get("DATASETS_DIR", EXPERIMENTS_DIR / "datasets"))
SRC_DIR = EXPERIMENTS_DIR.parent / "src"

RUNS = [1, 2, 3, 4, 5]
DECAY_MODELS = [f"tree_transformer_enc_dec_np{n}" for n in (1, 2, 4, 8, 16)]

# name of the paper for each model of models.sh
PAPER_NAMES = {
    "transformer": "Transformer",
    "tree_transformer_enc": "Tree-Transformer-Enc",
    "tree_transformer_enc_dec": "Tree-Transformer-Enc-Dec",
    **{m: f"Tree-Transformer-Enc-Dec_np={m.split('_np')[1]}" for m in DECAY_MODELS},
}


def model_folder(model, size, train_dataset, epochs, run):
    return RESULTS_DIR / f"train_{train_dataset}" / f"{model}_{size}_{epochs}ep" / f"run_{run}"


def _test_file(test_set):
    """fwd | bwd | fwd_bwd | comp_k1 .. comp_k4 -> the evaluated data file, and the prefix of the eval file names."""
    if test_set.startswith("comp_k"):
        name = f"data.compositionality_k_{test_set[len('comp_k'):]}"
        return DATASETS_DIR / "compositionality" / name, name
    return DATASETS_DIR / test_set / "data.test", "eval_test"


_test_sizes = {}


def test_size(test_set):
    if test_set not in _test_sizes:
        with open(_test_file(test_set)[0], encoding="utf-8") as f:
            _test_sizes[test_set] = sum(1 for _ in f)
    return _test_sizes[test_set]


_count_line = re.compile(r"^(\d+)/(\d+) \(([0-9.]+)%\)", re.MULTILINE)


def accuracy(model, size, train_dataset, epochs, run, test_set):
    """Accuracy (%) of the greedy decoding checked with SymPy (Eval_SymPy), i.e. the last
    "n_valid/n_total (x%)" line of the greedy_eval file. None if missing or not finished."""
    prefix = _test_file(test_set)[1]
    path = (model_folder(model, size, train_dataset, epochs, run) / f"eval_on_{test_set}"
            / f"{prefix}_check_integration.greedy_eval")
    if not path.is_file():
        return None
    with open(path, "rb") as f:  # only the end of the file (several MB)
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 20000))
        end = f.read().decode("utf-8", errors="ignore")
    counts = _count_line.findall(end)
    if not counts or int(counts[-1][1]) != test_size(test_set):
        return None
    return float(counts[-1][2])


def accuracies(model, size, train_dataset, epochs, test_set, runs=RUNS):
    """Accuracies of the finished evaluations of the given runs."""
    values = [accuracy(model, size, train_dataset, epochs, run, test_set) for run in runs]
    return [v for v in values if v is not None]


def mean_std(values, decimals=2, nb_runs=len(RUNS)):
    """"mean ± std" (np.std, population standard deviation), "(n runs)" if some runs are missing."""
    if not values:
        return "-"
    if len(values) == 1:
        text = f"{values[0]:.{decimals}f}"
    else:
        text = f"{np.mean(values):.{decimals}f} ± {np.std(values):.{decimals}f}"
    if len(values) < nb_runs:
        text += f" ({len(values)} run{'s' if len(values) > 1 else ''})"
    return text


def training_curve(model, size, train_dataset, epochs, run):
    """Per epoch, from train.log: train and validation losses, and accuracy (%) on the validation set
    with the token-level evaluation (Eval_Syntax). None if there is no train.log."""
    path = model_folder(model, size, train_dataset, epochs, run) / "train.log"
    if not path.is_file():
        return None
    curve = {"epoch": [], "train_loss": [], "valid_loss": [], "accuracy": []}
    loss_line = re.compile(r"epoch: (\d+), train_loss: ([0-9.]+), valid_loss: ([0-9.]+)")
    acc_line = re.compile(r"\d+/\d+ \(([0-9.]+)%\) equations were evaluated correctly")
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = loss_line.search(line)
            if m:
                curve["epoch"].append(int(m.group(1)))
                curve["train_loss"].append(float(m.group(2)))
                curve["valid_loss"].append(float(m.group(3)))
                continue
            m = acc_line.search(line)
            if m:
                curve["accuracy"].append(float(m.group(1)))
    return curve


def number_of_parameters(model, size, train_dataset, epochs, run):
    """"Number of trainable parameters" written in train.log."""
    path = model_folder(model, size, train_dataset, epochs, run) / "train.log"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "Number of trainable parameters" in line:
                return int(line.rsplit(":", 1)[1])
    return None

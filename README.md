# Do You Need More Than One Decay Factor? Tree Positional Encoding for Symbolic Mathematics

Code of the paper:

> Louis Roussel and Rashid Barket. [Do You Need More Than One Decay Factor? Tree Positional Encoding for Symbolic
> Mathematics](https://openreview.net/forum?id=gcRViOuS3d). Transactions on Machine Learning Research (TMLR), 2026.

Transformers are trained to integrate functions given in prefix notation (Lample & Charton,
2020), with the tree positional encoding of Shiv & Quirk (2019) extended to $n_p$ learned decay factors combined by a
learned projection, and evaluated on standard integration and on additive compositional generalisation
(Welleck et al., 2022).

The datasets of the paper can be downloaded at https://doi.org/10.5281/zenodo.24754449 (see
[Experiments/datasets/README.md](Experiments/datasets/README.md)); the scripts below can also regenerate them.

## Repository

```
src/                          data generation, models, training and evaluation (entry point: src/main.py)
├── envs/SymbolicIntegration/   expressions (vocabulary, trees, prefix notation), FWD and BWD generators
│                               (generators/), SymPy check of a predicted antiderivative (hyp_verifiers/)
└── models/
    ├── transformer/                          Transformer
    ├── tree_transformer_enc/                 Tree-Transformer-Enc (tree positional encoding in the encoder)
    ├── tree_transformer_enc_dec/             Tree-Transformer-Enc-Dec (in the encoder and the decoder)
    └── tree_transformer_enc_dec_multiple_p/  Tree-Transformer-Enc-Dec with n_p decay factors
                                              (embeddings.py: the tree positional encoding of Section 3.1)
Experiments/                  scripts reproducing the experiments of the paper
├── config.sh                   paths and common settings
├── models.sh                   the models, with the names of the paper
├── train.sh                    trains one model
├── eval.sh                     evaluates one model on one test set
├── data_generation/            datasets (Section 4.1)
├── paper/                      one script per section of the paper, calling train.sh and eval.sh
└── analysis/                   tables and figures, computed from the results
```

## Requirements

- **Linux**: the data generation and the SymPy evaluation use `signal.SIGALRM` for their timeouts.
- **About 14 GB of RAM** for the tree models: the tree positional encoding precomputes the codes of all the paths
  up to depth D = 25 (about 13 GB, shared by the encoder and the decoder).
- A GPU for the trainings.

## Reproducing the paper

### 0. Installation

```bash
conda create -n TTSM python=3.11 -y && conda activate TTSM
pip install torch --index-url https://download.pytorch.org/whl/<CUDA>   # cu118, cu126, cu128 or cpu
pip install -r requirements.txt
cd Experiments
```

SymPy 1.13.3 (`requirements.txt`) is the version used for the paper: other versions may integrate or simplify some
expressions differently. All the following commands are run from `Experiments/`.

### 1. Datasets (Section 4.1)

Either download the datasets of the paper at https://doi.org/10.5281/zenodo.24754449 and go to step 2: the archive
holds a `datasets/` folder, unzip it in `Experiments/` (`unzip TTSM_datasets.zip -d Experiments/`; layout in
[Experiments/datasets/README.md](Experiments/datasets/README.md)). Or generate new ones:

```bash
./data_generation/generate.sh fwd       # runs until stopped: stop it when there are enough pairs
./data_generation/generate.sh bwd       # (the paper: several hours, on several machines)
./data_generation/split.sh fwd          # merge, remove duplicates, 5,000 pairs for valid and test
./data_generation/split.sh bwd
python data_generation/merge_fwd_bwd.py
./data_generation/convert.sh fwd        # integer tokens, filter (depth > 25, more than 500 tokens)
./data_generation/convert.sh bwd
./data_generation/convert.sh fwd_bwd
```

`generate.sh` can be launched several times, on several machines: each launch writes to its own folder
(`datasets/<fwd|bwd>/generation/<host>_<pid>/`), and `split.sh` merges them all.
The additive compositionality datasets are built from the evaluations of trained models, at step 2.

### 2. Trainings and evaluations, section by section, in this order

```bash
./paper/5_1_model_scale.sh              # Transformer / Enc / Enc-Dec: 108 trainings, 324 evaluations
./paper/5_2_multiple_decay_factors.sh   # np = 1..16: 40 trainings, 40 evaluations
./paper/5_3_compositionality.sh         # builds the k = 1..4 datasets, then 192 evaluations (no training)
./paper/6_2_parameter_matched.sh        # parameter-matched baselines: 25 trainings, 25 evaluations
```

| script                                   | trainings | evaluations | paper                                 |
|------------------------------------------|-----------|-------------|---------------------------------------|
| `paper/5_1_model_scale.sh`               | 108       | 324         | Tables 5, 6, 12, 13; Figure 2         |
| `paper/5_2_multiple_decay_factors.sh`    | 40        | 40          | Tables 7, 14, 15, 16; Figures 3 to 7  |
| `paper/5_3_compositionality.sh`          | -         | 192         | Tables 8, 11, 17, 18, 19              |
| `paper/6_2_parameter_matched.sh`         | 25        | 25          | Tables 9, 10                          |

Section 5.3 needs the models of Sections 5.1 and 5.2. These scripts run everything one after the other, which
takes hundreds of GPU hours. On a cluster, print the list of jobs and submit them in parallel instead:

```bash
LIST=1 ./paper/5_1_model_scale.sh train > jobs_train.txt   # then, once they are done:
LIST=1 ./paper/5_1_model_scale.sh eval  > jobs_eval.txt
```

A single model:

```bash
./train.sh <model> <small|large> <fwd|bwd|fwd_bwd> <50|100> <run>
./eval.sh  <model> <small|large> <fwd|bwd|fwd_bwd> <50|100> <run> <fwd|bwd|fwd_bwd|comp_k1|comp_k2|comp_k3|comp_k4>
```

e.g. `./train.sh tree_transformer_enc_dec_np4 small fwd_bwd 100 1`, then
`./eval.sh tree_transformer_enc_dec_np4 small fwd_bwd 100 1 fwd_bwd`.

### 3. Tables and figures

```bash
python analysis/tables.py               # Tables 5 to 8, 10, 12 to 19 (accuracies, mean ± std over the runs)
python analysis/tables.py parameters    # Tables 4 and 9 (numbers of parameters)
python analysis/tree_depths.py          # Tables 2 and 11
python analysis/training_curves.py      # Figures 2 and 3   -> analysis/figures/
python analysis/decay_factors.py        # Figures 4 to 7    -> analysis/figures/
```

The numbers will be close to, not identical to, those of the paper: the data generation and the order of the
training data are random (no fixed seed). See also "Differences with the runs of the paper" below.

## Models

| name in the scripts               | paper                                                               |
|-----------------------------------|---------------------------------------------------------------------|
| `transformer`                     | Transformer                                                         |
| `tree_transformer_enc`            | Tree-Transformer-Enc                                                |
| `tree_transformer_enc_dec`        | Tree-Transformer-Enc-Dec                                            |
| `tree_transformer_enc_dec_np<N>`  | Tree-Transformer-Enc-Dec_{np=N}, N ∈ {1, 2, 4, 8, 16}               |
| `<model>_ff<D>`                   | same model with d_ff = D (parameter-matched baselines, Section 6.2) |

Sizes (Table 3): `small` (d = 128, d_ff = 512, 4 heads, 4 layers) and `large` (d = 512, d_ff = 2048, 8 heads,
6 layers). All tree models use n = 2 and D = 25. Training: Adam, learning rate 1e-4, batch size 32, epochs of
100,000 pairs; the kept model is the one with the lowest validation loss (`best_model.pt`).

## Options of the scripts

- Generated files go to `Experiments/datasets/` and `Experiments/results/`; set `DATASETS_DIR`, `RESULTS_DIR` to put
  them elsewhere, and `PYTHON` to use another interpreter.
- `DRY_RUN=1`: print the commands instead of running them.
- `./paper/<script>.sh train` (or `eval`): run one phase only. `LIST=1`: print one `train.sh` / `eval.sh` command per
  job.
- `CPU=1 ./eval.sh ...`: evaluate on CPU.
- Results: `results/train_<dataset>/<model>_<size>_<epochs>ep/run_<run>/` (`train.log`, `best_model.pt`,
  `eval_on_<test set>/`). The run number only names the folder: all runs start from the same initial weights
  (`torch.manual_seed(0)`) and differ by the order of the training data (shuffled with a time-based seed).

## Differences with the runs of the paper

Some scripts were rewritten after the experiments, to make them easier to run. The models and the training are
the same (same arguments, same numbers of parameters as Tables 4 and 9), with the following difference:

- **Transformer of Table 7.** In the paper, the Transformer of Table 7 comes from its own five trainings
  (69.84 ± 0.27), and the one of Table 6 from another five (69.88 ± 0.37) with the same configuration.
  The scripts train it once (`paper/5_1_model_scale.sh`) and use it for both tables.

## License

MIT, see [LICENSE](LICENSE).

## References

- G. Lample and F. Charton. Deep learning for symbolic mathematics. ICLR 2020.
- V. Shiv and C. Quirk. Novel positional encodings to enable tree-based transformers. NeurIPS 2019.
- S. Welleck, P. West, J. Cao and Y. Choi. Symbolic brittleness in sequence models: on systematic generalization in
  symbolic mathematics. AAAI 2022.

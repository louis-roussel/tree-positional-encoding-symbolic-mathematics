# Datasets

The datasets of the paper can be downloaded at: https://doi.org/10.5281/zenodo.24754449

The archive holds a `datasets/` folder: unzip it in `Experiments/` (not in `Experiments/datasets/`), e.g. from the
root of the repository `unzip TTSM_datasets.zip -d Experiments/`. This gives this layout:

```
datasets/
├── fwd/               data.train  data.valid  data.test
├── bwd/               data.train  data.valid  data.test
├── fwd_bwd/           data.train  data.valid  data.test
└── compositionality/  data.compositionality_k_1  data.compositionality_k_2  data.compositionality_k_3  data.compositionality_k_4
```

With them, step 1 of "Reproducing the paper" (`data_generation/`) can be skipped. `paper/5_3_compositionality.sh`
uses the compositionality datasets of this folder instead of building new ones.

#!/bin/bash
# Common settings, sourced by every script of this folder.
# PYTHON, DATASETS_DIR and RESULTS_DIR can be overridden from the environment, e.g.
#   RESULTS_DIR=/scratch/me/results ./train.sh transformer small fwd_bwd 100 1

EXPERIMENTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$EXPERIMENTS_DIR")"
MAIN="$REPO_DIR/src/main.py"

PYTHON="${PYTHON:-python}"
ENV_NAME=SymbolicIntegration
HYP_VERIFIER=check_integration

# generated datasets: $DATASETS_DIR/{fwd,bwd,fwd_bwd}/data.{train,valid,test}
#                     $DATASETS_DIR/compositionality/data.compositionality_k_{1,2,3,4}
DATASETS_DIR="${DATASETS_DIR:-$EXPERIMENTS_DIR/datasets}"
# trained models and evaluations
RESULTS_DIR="${RESULTS_DIR:-$EXPERIMENTS_DIR/results}"

# DRY_RUN=1: print the commands instead of running them
run() {
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "$@"
    else
        "$@"
    fi
}

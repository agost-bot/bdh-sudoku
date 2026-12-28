#!/usr/bin/env bash
# Run a script and write its output to a log whose first line is the command.
#     ./run.sh <name of the log> <script> <arguments>
# A process of a search has one thread: more of them get in the way of each other. The
# memory of the graphics card goes to a training in segments that can grow: a training at
# 81 cells with spare units needs nearly all of a card of 16 GiB.
set -u
cd "$(dirname "$0")"
name=$1
script=$2
shift 2
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "\$ OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF" \
    "PYTHONPATH=../../src python $script $*" > "logs/$name.log"
PYTHONPATH=../../src python "$script" "$@" >> "logs/$name.log" 2>&1

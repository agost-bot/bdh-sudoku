#!/usr/bin/env bash
# Run a script and write its output to a log of this folder whose first line is the command.
#     ./run.sh <name of the log> <script> <arguments>
# The script is one of this folder, or `../spare_places/pool.py`.
# A process of a search has one thread: more of them get in the way of each other.
set -u
cd "$(dirname "$0")"
name=$1
script=$2
shift 2
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "\$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python $script $*" > "logs/$name.log"
PYTHONPATH=../../src python "$script" "$@" >> "logs/$name.log" 2>&1

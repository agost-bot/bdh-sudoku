#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. A measurement needs no graphics
# card: with 32 processes, that of the task `knight` takes about 40 minutes, most of it
# for its 20,000 answers. The training needs one, and about 45 minutes. A run that fails
# ends the script.
set -eu
cd "$(dirname "$0")"
mkdir -p notes
rm -f notes/*.txt
cpu="workers=32 threads=16"
./run.sh knight_0 measure.py task=knight seed=0 $cpu
./run.sh knight_1 measure.py task=knight seed=1 $cpu
./run.sh sudoku_0 measure.py task=sudoku seed=0 $cpu
# The search for a puzzle of this task with as few clues as it finds takes minutes: the
# sets start with a share of 0.2.
./run.sh consecutive_0 measure.py task=consecutive seed=0 shares=0.2,0.3,0.4,0.5,0.6,0.7 $cpu
./run.sh learn_knight learn.py task=knight seeds=0 compare=500 share=0.0 \
    notes=notes/learn_knight.txt device=cuda workers=24 threads=12

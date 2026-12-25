#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The script of each run is that of
# `../never_both`. A run needs a graphics card with 16 GiB, and about half an hour. A run
# that fails ends the script. A training adds its lines to its file of notes, so the files
# of notes of these runs go first, and no other file of notes.
set -eu
cd "$(dirname "$0")"
mkdir -p notes
learn=../never_both/learn.py
full="size=full compare=500 share=0.0 device=cuda workers=24 threads=12 marks=1 forced=1"
# The plain Sudoku, with the three targets from a count or a mark.
for seed in 200 201 202 203 204 205; do
    rm -f "notes/sudoku_$seed.txt"
    ./run.sh "sudoku_$seed" $learn $full task=sudoku "seeds=$seed" together=6000 \
        "notes=notes/sudoku_$seed.txt"
done
# The task `king`, which no choice of the three targets read.
for seed in 200 201 202 203 204 205; do
    rm -f "notes/king_$seed.txt"
    ./run.sh "king_$seed" $learn $full task=king "seeds=$seed" together=16000 spread=1 \
        "notes=notes/king_$seed.txt"
done

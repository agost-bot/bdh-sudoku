#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The script of each run is that of
# `../never_both`. A run of the small size needs no graphics card, and about an hour with
# one thread. A run of the full size needs one with 16 GiB. A run that fails ends the
# script. A training adds its lines to its file of notes, so the files of notes of these
# runs go first, and no other file of notes.
set -eu
cd "$(dirname "$0")"
mkdir -p notes
rm -f notes/small_sums_0.txt notes/small_count_0.txt notes/small_count_1.txt
rm -f notes/small_count_2.txt notes/full_count_0.txt notes/full_count_1.txt
learn=../never_both/learn.py
small="size=small task=sudoku compare=2000 share=0.0 device=cpu workers=4 threads=4"
# A run on the processor does not see the graphics card: the optimizer of torch takes
# memory of a card that it sees, also for a training on the processor. The setting is for
# these four runs only: a run of the full size sees the cards that the caller gave it.
# The sum that a person wrote, for the comparison.
CUDA_VISIBLE_DEVICES= ./run.sh small_sums_0 $learn $small seeds=0 notes=notes/small_sums_0.txt
# The removal of the count.
CUDA_VISIBLE_DEVICES= ./run.sh small_count_0 $learn $small seeds=0 together=2000 \
    notes=notes/small_count_0.txt
CUDA_VISIBLE_DEVICES= ./run.sh small_count_1 $learn $small seeds=1 together=2000 \
    notes=notes/small_count_1.txt
CUDA_VISIBLE_DEVICES= ./run.sh small_count_2 $learn $small seeds=2 together=2000 \
    notes=notes/small_count_2.txt
full="size=full task=sudoku compare=500 share=0.0 device=cuda workers=24 threads=12"
./run.sh full_count_0 $learn $full seeds=0 together=6000 notes=notes/full_count_0.txt
./run.sh full_count_1 $learn $full seeds=1 together=6000 notes=notes/full_count_1.txt
# Are the puzzles of the runs of the full size new for their training? Two counts with no
# graphics card.
count="compare=500 share=0.0 together=6000 workers=32"
./run.sh overlap_0 ../never_both/overlap.py task=sudoku seed=0 $count
./run.sh overlap_1 ../never_both/overlap.py task=sudoku seed=1 $count

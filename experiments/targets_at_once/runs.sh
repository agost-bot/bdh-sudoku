#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The script of each run is that of
# `../never_both`. A run of the full size needs a graphics card with 16 GiB, and about half
# an hour. A run of the small size needs no graphics card, and about an hour with 4
# processors. A run that fails ends the script. A training adds its lines to its file of
# notes, so the files of notes of these runs go first, and no other file of notes.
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
# The plain Sudoku of the small size. A run on the processor does not see the graphics
# card: the optimizer of torch takes memory of a card that it sees, also for a training on
# the processor.
small="size=small compare=2000 share=0.0 device=cpu workers=4 threads=4 marks=1 forced=1"
for seed in 200 201 202 203 204 205; do
    rm -f "notes/small_sudoku_$seed.txt"
    CUDA_VISIBLE_DEVICES= ./run.sh "small_sudoku_$seed" $learn $small task=sudoku \
        "seeds=$seed" together=2000 "notes=notes/small_sudoku_$seed.txt"
done
# The task `corners` of the small size: the first and the last cell never have the same
# digit (`../never_both_learned`).
for seed in 200 201 202 203 204 205; do
    rm -f "notes/small_corners_$seed.txt"
    CUDA_VISIBLE_DEVICES= ./run.sh "small_corners_$seed" $learn $small task=corners \
        "seeds=$seed" together=2000 "notes=notes/small_corners_$seed.txt"
done
# Are the puzzles of the runs of the full size new for their training? Counts with no
# graphics card.
overlap=../never_both/overlap.py
count="compare=500 share=0.0 workers=8"
for seed in 200 201 202 203 204 205; do
    CUDA_VISIBLE_DEVICES= ./run.sh "overlap_sudoku_$seed" $overlap task=sudoku "seed=$seed" \
        $count together=6000
done
for seed in 200 201 202 203 204 205; do
    CUDA_VISIBLE_DEVICES= ./run.sh "overlap_king_$seed" $overlap task=king "seed=$seed" \
        $count together=16000
done
# What a count of the answers gives in the place of the two sentences that are left in
# the target of the removal: counts with no graphics card and no training.
CUDA_VISIBLE_DEVICES= ./run.sh removal_small removal_count.py size=small task=sudoku seed=200 \
    together=2000 workers=8
CUDA_VISIBLE_DEVICES= ./run.sh removal_sudoku removal_count.py size=full task=sudoku seed=200 \
    together=6000 workers=8
CUDA_VISIBLE_DEVICES= ./run.sh removal_king removal_count.py size=full task=king seed=200 \
    together=16000 workers=8
# Where does a rule that reads only the answers stop the draw of the answers of the count
# of the pairs? Counts with no graphics card and no training. The script was committed
# before its six runs for the task `king`.
stop="orders=100 workers=24"
CUDA_VISIBLE_DEVICES= ./run.sh stop_corners stop_count.py size=small task=corners seed=200 \
    answers=8000 step=10 $stop
CUDA_VISIBLE_DEVICES= ./run.sh stop_sudoku stop_count.py size=full task=sudoku seed=200 \
    answers=40000 $stop
CUDA_VISIBLE_DEVICES= ./run.sh stop_knight stop_count.py size=full task=knight seed=0 \
    answers=20000 $stop
for seed in 200 201 202 203 204 205; do
    CUDA_VISIBLE_DEVICES= ./run.sh "stop_king_$seed" stop_count.py size=full task=king \
        "seed=$seed" answers=40000 $stop
done
# A check of the rule with seeds that no count of the script read before. It was added to
# the plan after the nine counts above, with the value 4 of `times` fixed.
for seed in 201 202 203 204 205; do
    CUDA_VISIBLE_DEVICES= ./run.sh "stop_check_corners_$seed" stop_count.py size=small \
        task=corners "seed=$seed" answers=8000 step=10 $stop
done
for seed in 201 202 203 204 205; do
    CUDA_VISIBLE_DEVICES= ./run.sh "stop_check_sudoku_$seed" stop_count.py size=full \
        task=sudoku "seed=$seed" answers=40000 $stop
done
for seed in 206 207 208 209 210 211; do
    CUDA_VISIBLE_DEVICES= ./run.sh "stop_check_king_$seed" stop_count.py size=full \
        task=king "seed=$seed" answers=40000 $stop
done
CUDA_VISIBLE_DEVICES= ./run.sh stop_check_knight_1 stop_count.py size=full task=knight seed=1 \
    answers=20000 $stop
# A check of the task `king` with seeds of its own. It was added to the plan after the 24
# runs above: no run before has one of these seeds, and they are 10 apart.
for seed in 300 310 320 330 340 350; do
    rm -f "notes/king_$seed.txt"
    ./run.sh "king_$seed" $learn $full task=king "seeds=$seed" together=16000 spread=1 \
        "notes=notes/king_$seed.txt"
done
for seed in 300 310 320 330 340 350; do
    CUDA_VISIBLE_DEVICES= ./run.sh "overlap_king_$seed" $overlap task=king "seed=$seed" \
        $count together=16000
done

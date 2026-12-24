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
rm -f notes/small_count_2.txt notes/knight_count_0.txt notes/consecutive_count_0.txt
learn=../never_both/learn.py
small="size=small task=corners compare=2000 share=0.0 device=cpu workers=4 threads=4"
# A run on the processor does not see the graphics card: the optimizer of torch takes
# memory of a card that it sees, also for a training on the processor. The setting is for
# these four runs only: a run of the full size sees the cards that the caller gave it.
# The sum that a person wrote for the removal, for the comparison.
CUDA_VISIBLE_DEVICES= ./run.sh small_sums_0 $learn $small seeds=0 notes=notes/small_sums_0.txt
# The removal of the count.
CUDA_VISIBLE_DEVICES= ./run.sh small_count_0 $learn $small seeds=0 together=2000 \
    notes=notes/small_count_0.txt
CUDA_VISIBLE_DEVICES= ./run.sh small_count_1 $learn $small seeds=1 together=2000 \
    notes=notes/small_count_1.txt
CUDA_VISIBLE_DEVICES= ./run.sh small_count_2 $learn $small seeds=2 together=2000 \
    notes=notes/small_count_2.txt
card="device=cuda workers=24 threads=12"
# With `spread=1` a log also has how the guesses of the runs spread over the puzzles.
./run.sh knight_count_0 $learn size=full task=knight compare=500 share=0.0 $card seeds=0 \
    together=16000 spread=1 notes=notes/knight_count_0.txt
# A puzzle of this task with as few clues as the search finds takes minutes to make: the
# puzzles of the runs have 16 clues.
./run.sh consecutive_count_0 $learn size=full task=consecutive compare=500 share=0.2 $card \
    seeds=0 together=8000 spread=1 notes=notes/consecutive_count_0.txt
# Are the puzzles of the runs of the full size new for their training? Two counts with no
# graphics card.
./run.sh overlap_knight ../never_both/overlap.py task=knight seed=0 compare=500 share=0.0 \
    together=16000 workers=32
./run.sh overlap_consecutive ../never_both/overlap.py task=consecutive seed=0 compare=500 \
    share=0.2 together=8000 workers=32

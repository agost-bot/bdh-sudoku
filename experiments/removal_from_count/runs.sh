#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. Without an argument, each group
# runs. With the names of groups, only these run:
#     ./runs.sh pool8 pool16 earlier pool0 harder
# A training needs a graphics card, with 3 GiB of its memory, and 4 to 25 minutes. The
# groups `pool8`, `pool16`, `earlier` and `pool0` can run at the same time on one card.
# The group `harder` needs no card. A run that fails ends the script. A training adds its
# lines to its file of notes, so the file of notes of a run goes first.
set -eu
cd "$(dirname "$0")"
groups=${*:-pool8 pool16 earlier pool0 harder}
for group in $groups; do
    case $group in
    pool8 | pool16 | earlier | pool0 | harder) ;;
    *)
        echo "There is no group $group." >&2
        exit 1
        ;;
    esac
done
mkdir -p notes
learn=../never_both/learn.py
seeds="400 401 402 403 404 405"
# The three rule chains with their three targets from counts and marks, as the runs of the
# small size of `../targets_at_once`, and with the count of the removal.
small="size=small task=sudoku compare=2000 share=0.0 device=cuda workers=4 threads=4"
small="$small marks=1 forced=1 together=2000 ruled=1"
for group in $groups; do
    case $group in
    pool8 | pool16)
        # The runs of the two bars: a model with 8 spare units, and one with 16.
        pool=${group#pool}
        for seed in $seeds; do
            rm -f "notes/${group}_$seed.txt"
            ./run.sh "${group}_$seed" $learn $small "seeds=$seed" "pool=$pool" \
                "notes=notes/${group}_$seed.txt"
        done
        ;;
    earlier)
        # The cost of the weights and the steps of the earlier experiments, with 8 spare
        # units. No bar.
        for seed in $seeds; do
            rm -f "notes/earlier_$seed.txt"
            ./run.sh "earlier_$seed" cost_and_steps.py cost=1e-4 steps=30000 $small \
                "seeds=$seed" pool=8 "notes=notes/earlier_$seed.txt"
        done
        ;;
    pool0)
        # No spare unit: the places of the hand-written model. No bar.
        for seed in 400 401; do
            rm -f "notes/pool0_$seed.txt"
            ./run.sh "pool0_$seed" $learn $small "seeds=$seed" "notes=notes/pool0_$seed.txt"
        done
        ;;
    harder)
        # The states in which the count removes more than the two sentences: counts with
        # no graphics card and no training, in the states of the lessons of the runs.
        for seed in $seeds; do
            CUDA_VISIBLE_DEVICES= ./run.sh "harder_$seed" harder.py size=small task=sudoku \
                "seed=$seed" together=2000 marks=1 forced=1 workers=4
        done
        ;;
    esac
done

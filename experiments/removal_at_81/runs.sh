#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. Without an argument, each group
# runs. With the names of groups, only these run:
#     ./runs.sh run_400 cost_400 plain_400 harder
# The groups `plain_401`, `plain_402` and `plain_403` are the run `plain_400` with three
# other seeds.
# A run of a seed needs a graphics card with 9 GiB of free memory, 24 processors and
# about 2 hours 30 minutes: it runs alone on the card. The group `harder` needs no card:
# 16 processors, 15 GiB of memory and 20 minutes for each of its four counts. A run that
# fails ends the script. A training adds its lines to its file of notes, so the file of
# notes of a run goes first.
set -eu
cd "$(dirname "$0")"
groups=${*:-run_400 cost_400 plain_400 plain_401 plain_402 plain_403 harder}
for group in $groups; do
    case $group in
    run_400 | cost_400 | plain_40[0-3] | harder) ;;
    *)
        echo "There is no group $group." >&2
        exit 1
        ;;
    esac
done
mkdir -p notes
# The lesson of the three rule chains at 81 cells, with their three targets from counts
# and marks and with the count of the removal: 15,000 puzzles, 600,000 states that are
# drawn, a model with 24 spare units, and a test with 500 puzzles for the learned model.
full="size=full task=sudoku lesson=15000 random=200000 few=400000 marks=1 forced=1"
for group in $groups; do
    case $group in
    run_*)
        # One training of the chain `writes`, with the two options of the pilot.
        seed=${group#run_}
        rm -f "notes/run_$seed.txt"
        ./run.sh "run_$seed" training_options.py returns=8 rate=0.005 tries=1 $full \
            pool=24 compare=500 share=0.0 device=cuda workers=24 threads=12 \
            "seeds=$seed" "notes=notes/run_$seed.txt"
        ;;
    cost_*)
        # After the first run: a tenth of the cost of the size of a weight, and no limit
        # for the list of mistakes.
        seed=${group#cost_}
        rm -f "notes/cost_$seed.txt"
        ./run.sh "cost_$seed" training_options.py cost=1e-4 rate=0.005 tries=1 $full \
            pool=24 compare=500 share=0.0 device=cuda workers=24 threads=12 \
            "seeds=$seed" "notes=notes/cost_$seed.txt"
        ;;
    plain_*)
        # After the second run: the settings of 16 cells with no other option, and one
        # training.
        seed=${group#plain_}
        rm -f "notes/plain_$seed.txt"
        ./run.sh "plain_$seed" training_options.py tries=1 $full \
            pool=24 compare=500 share=0.0 device=cuda workers=24 threads=12 \
            "seeds=$seed" "notes=notes/plain_$seed.txt"
        ;;
    harder)
        # The states in which the count removes more than the two sentences, with no
        # training.
        for seed in 400 401 402 403; do
            CUDA_VISIBLE_DEVICES= ./run.sh "harder_$seed" ../removal_from_count/harder.py \
                $full "seed=$seed" workers=16
        done
        ;;
    esac
done

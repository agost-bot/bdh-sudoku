#!/usr/bin/env bash
# The comparison of two shares of resting on fresh seeds: 48 trainings in 6 jobs.
#     ./compare.sh <folder of the new logs>
# It needs a graphics card with 8 GiB of free memory, 48 processors and about 100 minutes.
# The logs of the run of 2026-12-31 are in `logs/comparison`. The script writes to another
# folder, and `compare.py comparison <folder>` counts the result there.
#
# The text below was written before that run, on 2026-12-31.
#
# The question: is there one share of resting that serves both parts, with the model that
# the script names for each training (the part `export` of a line)? That model is: the
# whole numbers of the training, if it ends with whole numbers that fit and that are right
# in each example of its lesson; if not, the model in fine steps, if it fits; if not, the
# simple model, if it fits; if not, no model. The rule reads the lesson only.
#
# The runs: the Sudoku part (chain `writes`) with the 12 seeds 600, 620, ... 820, and the
# maze part (chain `moves`) with the 12 seeds 1200, 1220, ... 1420, each with the shares
# 0.0 and 0.02 of resting: 48 trainings in 6 jobs. One training for each seed, the small
# sizes, the unit 65536. No earlier run of this repository used these seeds, and each runs
# one time. The seeds are 20 apart: a lesson of the maze makes its test with its seed plus
# 5, so two maze seeds that are 5 apart share mazes.
#
# The rule: a seed is passed if its job ends with the exit status 0, the log of the job has
# exactly one line of a training for it, and `export.passes` of this line is true. A log
# with a seed that is not a seed of its job, or with a head line for another task or
# share, makes its job a failed job: each seed of a failed job is not passed. A share
# serves both parts if 10 or more of the 12 Sudoku seeds and 9 or more of the 12 maze
# seeds are passed. If both shares serve both parts, the result is the share 0.0: no
# resting. If one does, the result is that share. If none does, the comparison fails.
#
# Reported next to it, with no rule: `fine_only.passes` (the model in fine steps of each
# training, with no use of its whole numbers of the last stage), the model `fine` alone,
# the model `whole` alone, and the kind of each named model.
#
# A note after the run: the sentence on the seeds is too wide. The maze seed 1400 was the
# seed of a second training of a Sudoku seed in `../removal_from_count/notes`. No earlier
# training of the maze has a seed of the maze part, and no earlier training has a seed of
# the Sudoku part.
#
# Three jobs on the graphics card at one time, 16 processor threads each. The script keeps
# the tables of each training in folders `copies_<task>_<share>` next to the logs.
set -u
if [ $# -ne 1 ]; then
    echo "compare.sh <folder of the new logs>: a folder that is not there." >&2
    exit 1
fi
# The folder of the logs, from the folder of the call. Only one start can make a folder:
# a second start does not write into the logs of the first one, also at the same time.
mkdir -p "$(dirname "$1")" || exit 1
if ! mkdir "$1" 2> /dev/null; then
    echo "The folder $1 is there, or the script cannot make it." >&2
    exit 1
fi
logs=$(cd "$1" && pwd) || exit 1
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4 PYTHONPATH=src:tests PYTHONDONTWRITEBYTECODE=1
script=experiments/fine_unit/trainings.py
date -u > "$logs/compare.start"
lane() {
    # lane <cores> <task> <seeds> <name>: the share 0.0 first, then the share 0.02.
    for rest in 0.0 0.02; do
        taskset -c "$1" python -u $script "task=$2" "seeds=$3" rest=$rest device=cuda \
            threads=8 $5 "copies=$logs/copies_$2_$rest" > "$logs/$2_${rest}_$4.log" 2>&1
        echo "$2 $rest $4: exit $?" >> "$logs/lanes.end"
    done
}
lane 0-15 sudoku 600,620,640,660,680,700 a workers=8 &
one=$!
lane 16-31 sudoku 720,740,760,780,800,820 b workers=8 &
two=$!
lane 32-47 maze 1200,1220,1240,1260,1280,1300,1320,1340,1360,1380,1400,1420 c "" &
three=$!
wait $one $two $three
date -u >> "$logs/lanes.end"
mv "$logs/lanes.end" "$logs/compare.end"

#!/usr/bin/env bash
# The earlier seeds, with the code of the comparison: 40 trainings in 12 jobs.
#     ./earlier.sh <folder of the new logs>
# The logs of the run of 2026-12-31 are in `logs/earlier`. The script writes to another
# folder, and `compare.py earlier <folder>` counts the trainings there.
# These are the seeds that were read while the method was made: the Sudoku seeds 400 to
# 405 and the maze seeds 30 to 33, with the shares 0.0, 0.02, 0.05 and 0.1 of resting. They
# are no part of the result of the comparison, and they have no rule. `compare.py` counts
# them. The script needs a graphics card with 8 GiB of free memory, 48 processors and about
# 90 minutes.
set -u
if [ $# -ne 1 ]; then
    echo "earlier.sh <folder of the new logs>: a folder that is not there." >&2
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
date -u > "$logs/earlier.start"
lane() {
    # lane <cores> <task> <seeds> <name>: one share after the other.
    for rest in 0.0 0.02 0.05 0.1; do
        taskset -c "$1" python -u $script "task=$2" "seeds=$3" rest=$rest device=cuda \
            threads=8 $5 "copies=$logs/copies_$2_$rest" > "$logs/$2_${rest}_$4.log" 2>&1
        echo "$2 $rest $4: exit $?" >> "$logs/lanes.end"
    done
}
lane 0-15 sudoku 400,401,402 a workers=8 &
one=$!
lane 16-31 sudoku 403,404,405 b workers=8 &
two=$!
lane 32-47 maze 30,31,32,33 c "" &
three=$!
wait $one $two $three
date -u >> "$logs/lanes.end"
mv "$logs/lanes.end" "$logs/earlier.end"

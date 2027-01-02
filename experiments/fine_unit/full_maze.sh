#!/usr/bin/env bash
# The 12 seeds of the maze of the comparison with the share 0.02 of resting. Each seed
# trains again, and its weights are put into the grid of 16 by 16 cells and checked
# there: one seed after the other, each alone on the graphics card.
#     ./full_maze.sh <folder of the new logs>
# The chain `moves` trains with the sizes of the small model, with the seed, the lesson
# and the settings of the comparison. The script does not read the weights of the
# comparison. It needs a graphics card with 8 GiB of free memory, 24 processors and about
# 50 minutes. The README of the experiment has the largest memory of a process of a run.
# The logs of the run are in `logs/full/maze`, and `full.py` counts them.
#
# The rule, written before the first run, on 2026-12-31: a seed is passed if its job ends
# with the exit status 0, its log has exactly one line of a training, `export.passes` of
# this line is true, and `export.passes` of the line of the same seed in the log of the
# comparison at the small size (`logs/comparison/maze_0.02_c.log`) is true too. The share
# serves the maze of 16 by 16 cells with 9 or more of the 12 seeds passed.
set -u
# The folder of the argument is read from the folder of the call only.
unset CDPATH
if [ $# -ne 1 ]; then
    echo "full_maze.sh <folder of the new logs>: a folder that is not there." >&2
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
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src:tests PYTHONDONTWRITEBYTECODE=1
small=experiments/fine_unit/logs/comparison/maze_0.02_c.log
date -u > "$logs/maze.start"
for seed in 1200 1220 1240 1260 1280 1300 1320 1340 1360 1380 1400 1420; do
    log="$logs/maze_full_0.02_$seed.log"
    begin=$(date +%s)
    taskset -c 0-23 python -u experiments/fine_unit/trainings.py task=maze size=full \
        "seeds=$seed" rest=0.02 device=cuda threads=12 "copies=$logs/copies" \
        "keep=$logs/keep" > "$log" 2>&1
    status=$?
    passed=$(python - "$log" "$small" "$seed" <<'PY'
import json, sys
def export(path, seed):
    lines = [json.loads(line) for line in open(path) if line.startswith("{")]
    mine = [line for line in lines if "training" in line and line.get("seed") == seed]
    return int(len(mine) == 1 and mine[0]["export"]["passes"] is True)
seed = int(sys.argv[3])
print(export(sys.argv[1], seed), export(sys.argv[2], seed))
PY
)
    echo "seed $seed: exit $status, passed at 16 by 16 and at the small size: $passed," \
        "$(( $(date +%s) - begin )) s, $(date -u +%FT%TZ)" >> "$logs/maze.lanes"
done
date -u >> "$logs/maze.lanes"
mv "$logs/maze.lanes" "$logs/maze.end"

#!/usr/bin/env bash
# The chain `writes` of the Sudoku of 81 cells with the last weights in fine steps: one
# training for each seed, one seed after the other, each alone on the graphics card.
#     ./full_sudoku.sh <folder of the new logs> <share of resting> <on|off> <seed> [<seed> ...]
# The third argument is the stop check of the chain. With `on`, a training stops if more
# than one tenth of the examples of its lesson is wrong at a check (`give_up` of
# `inner.learn`). With `off`, the chain has the share 0 for this, and no training stops.
# The script needs a graphics card with 12 GiB of free memory, 24 processors and about 2
# hours 40 minutes for each seed that trains to its end. The logs of the runs are in
# `logs/full`, and `full.py` counts them.
#
# The rule, written before the first run, on 2026-12-31: a seed is passed if its job ends
# with the exit status 0, its log has exactly one line of a training, and `export.passes`
# of this line is true. A setting serves the Sudoku of 81 cells with 3 or more of 4 seeds
# passed. The script stops after the second seed that is not passed: the rule is then
# decided.
#
# A note after the runs. The runs with the stop check failed by this rule, with the shares
# 0.02 and 0.00155. The runs with `off` came after that, with the same rule and the same
# seeds. They are runs of a changed method on seeds that were read before: they are no
# fair measure.
#
# With the variable KEPT, the folder of the kept trainings of an earlier run, the script
# reads a training of that folder and does not train it again: only the checks run. The
# file of a training has a digest of its chain, its options and its examples in its name.
# If the folder has no file for a seed, the job of the seed fails and the script does not
# train (`train=no` of `trainings.py`). The folder is read from the folder of the call.
# The script stops if the variable has no value or if the folder is not there. Without the
# variable, the script keeps its trainings in the folder `keep` of the logs.
set -u
# A folder of the arguments is read from the folder of the call only.
unset CDPATH
if [ $# -lt 4 ] || { [ "$3" != on ] && [ "$3" != off ]; }; then
    echo "full_sudoku.sh <folder of the new logs> <share of resting> <on|off> <seed> ..." >&2
    exit 1
fi
# The name of a log has the share as the head of a log has it, and `full.py` reads the
# logs by these names: 0.02, and not .02 or 0.020. Each digit is written out: in some
# locales a range of digits has other signs too.
digit='[0123456789]'
some='[123456789]'
if ! [[ $2 =~ ^0\.(0|0{0,3}$some|0{0,3}$some$digit{0,10}$some)$ ]]; then
    echo "The share of resting is written as 0.02: a 0, a point, and digits with no 0 at" >&2
    echo "the end. It is 0.0 for no resting, or 0.0001 or more, and below 1, with 12" >&2
    echo "digits at most from its first digit that is not 0." >&2
    exit 1
fi
kept=
if [ -n "${KEPT+set}" ]; then
    kept=$([ -n "$KEPT" ] && cd -- "$KEPT" 2> /dev/null && pwd) || {
        echo "The folder '$KEPT' of the kept trainings is not there." >&2
        exit 1
    }
fi
# The folder of the logs, from the folder of the call. Only one start can make a folder:
# a second start does not write into the logs of the first one, also at the same time.
mkdir -p "$(dirname "$1")" || exit 1
if ! mkdir "$1" 2> /dev/null; then
    echo "The folder $1 is there, or the script cannot make it." >&2
    exit 1
fi
logs=$(cd "$1" && pwd) || exit 1
share=$2
stop=()
[ "$3" = off ] && stop=(give_up=0)
shift 3
# With the folder of KEPT, a run only reads its trainings.
train=()
[ -n "$kept" ] && train=(train=no)
kept=${kept:-$logs/keep}
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src:tests PYTHONDONTWRITEBYTECODE=1
failed=0
date -u > "$logs/sudoku.start"
for seed in "$@"; do
    log="$logs/sudoku_full_${share}_$seed.log"
    taskset -c 0-23 python -u experiments/fine_unit/trainings.py task=sudoku size=full \
        "seeds=$seed" "rest=$share" "${stop[@]}" device=cuda threads=12 workers=24 \
        "copies=$logs/copies" "keep=$kept" "${train[@]}" "notes=$logs/notes_$seed.txt" \
        > "$log" 2>&1
    status=$?
    passed=$(python - "$log" "$seed" <<'PY'
import json, sys
lines = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
mine = [line for line in lines if "training" in line and line.get("seed") == int(sys.argv[2])]
print(int(len(mine) == 1 and mine[0]["export"]["passes"] is True))
PY
)
    [ "$status" -eq 0 ] && [ "$passed" = 1 ] || failed=$((failed + 1))
    echo "seed $seed: exit $status, passed $passed, $(date -u +%FT%TZ)" >> "$logs/sudoku.lanes"
    if [ "$failed" -ge 2 ]; then
        echo "stopped: $failed seeds are not passed" >> "$logs/sudoku.lanes"
        break
    fi
done
date -u >> "$logs/sudoku.lanes"
mv "$logs/sudoku.lanes" "$logs/sudoku.end"

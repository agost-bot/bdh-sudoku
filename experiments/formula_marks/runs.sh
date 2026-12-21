#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. They need no graphics card: with 20
# processes, about 6 minutes for `sizes`, about 5 for `fresh` and about 5 for `inside`. A
# run that fails ends the script.
set -eu
cd "$(dirname "$0")"
# The forms of a score, on the formulas that the choice of the form read (draw 0).
./run.sh sizes learn.py seeds=0,1,2,3,4,5 forms=4:16,8:16,16:16,8:8,8:32 workers=20
# The form of the default on the formulas of a second draw (draw 1), next to the nets of
# `../formula_guess`.
./run.sh fresh learn.py seeds=0,1,2,3,4,5 forms=8:16 draw=1 nets=train workers=20
# The model with each score of `fresh` in its neurons, on the same formulas.
./run.sh inside inside.py log=fresh events=all threads=12 workers=20

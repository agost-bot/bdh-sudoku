#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. They need no graphics card: about 4
# minutes for the trainings and about 2.5 for the searches, with 20 processes. A run that
# fails ends the script.
set -eu
cd "$(dirname "$0")"
./run.sh train train.py seeds=0,1,2,3,4,5 kinds=both,own,opposite workers=20
./run.sh fresh searches.py logs=train formulas=2000 turns=all workers=20

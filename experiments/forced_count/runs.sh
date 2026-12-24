#!/usr/bin/env bash
# The runs of this experiment, one after the other, with a graphics card and 16
# processors. The full size needs `data/train.csv`.
#     ./runs.sh
set -eu
cd "$(dirname "$0")"
seeds=seeds=0,1,2,3,4,5
# The count of the answers as the target, with the places of an answer as the sites.
./run.sh forced_small train.py size=small $seeds device=cuda
./run.sh forced_full train.py size=full $seeds device=cuda
# The count with one site: no two weights are shared.
./run.sh one_small train.py size=small $seeds device=cuda sites=one
./run.sh one_full train.py size=full $seeds device=cuda sites=one
# The sentence of the earlier lessons, with the places as the sites.
./run.sh sentence_small train.py size=small $seeds device=cuda forced=0
./run.sh sentence_full train.py size=full $seeds device=cuda forced=0
# The script of the earlier experiment with the code of this one: the lines of
# `../guess_inside/logs/naked_small.log` again.
./run.sh before_small ../guess_inside/naked.py size=small $seeds device=cuda
# Seeds that no trial of the form of the lesson ran.
fresh=seeds=100,101,102,103,104,105
./run.sh fresh_small train.py size=small $fresh device=cuda
./run.sh fresh_full train.py size=full $fresh device=cuda

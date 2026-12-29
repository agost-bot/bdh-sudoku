#!/usr/bin/env bash
# The runs of this experiment, one after the other.
#     ./runs.sh
# The two counts need no graphics card: one processor, 10 GiB of memory and about 10
# minutes for each. The trainings are those of `../search_sentences/runs.sh` for the
# formulas, with the count of the removal in the place of the table of the pairs: a
# graphics card, 16 processors and about 30 minutes. The three short trainings at the
# end need no graphics card: one processor and about 10 minutes together.
set -eu
cd "$(dirname "$0")"
counts="same.py seeds=0,1,2,3,4,5,6,7,8,9,10,11 answers=2000,10,20,40,80"
CUDA_VISIBLE_DEVICES= ./run.sh same_small $counts size=small
CUDA_VISIBLE_DEVICES= ./run.sh same_full $counts size=full
formulas="../formula_answers/train.py seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16"
./run.sh ruled_small $formulas ruled=1 size=small
./run.sh ruled_full $formulas ruled=1 size=full
# The chain `writes` with the count and too few answers, at the small size and with no
# graphics card: lessons of 10, 20 and 40 formulas. The test of a lesson has a fifth as
# many.
few="../formula_answers/train.py seeds=0,1,2,3,4,5 size=small chains=writes random=20000"
CUDA_VISIBLE_DEVICES= ./run.sh few_10 $few few=5000 ruled=1 lesson=10
CUDA_VISIBLE_DEVICES= ./run.sh few_20 $few few=5000 ruled=1 lesson=20
CUDA_VISIBLE_DEVICES= ./run.sh few_40 $few few=5000 ruled=1 lesson=40

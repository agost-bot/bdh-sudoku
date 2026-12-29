#!/usr/bin/env bash
# The runs of this experiment, one after the other: about 3 hours with a graphics card
# and 16 processors. The full size of Sudoku needs `data/train.csv`.
#     ./runs.sh
# The formulas with the count for the removal, and the maze with the marks of the ends of
# the ways: the seeds of `../formula_answers/runs.sh` and of `../maze_ways/runs.sh`. The
# maze has the cells as the sites of `arrived`, and one site in the runs `maze_one`.
set -eu
cd "$(dirname "$0")"
seeds=seeds=0,1,2,3,4,5
formulas="../formula_answers/train.py $seeds device=cuda compare=200 threads=16 together=2000"
./run.sh formulas_small $formulas size=small
./run.sh formulas_full $formulas size=full
maze="../maze_ways/train.py $seeds device=cuda compare=2000 threads=16 marks=1"
./run.sh maze_small $maze cells=1 size=small
./run.sh maze_full $maze cells=1 size=full
./run.sh maze_one_small $maze size=small
./run.sh maze_one_full $maze size=full
# With no new argument: the lines of `../maze_ways/logs/train_small.log` again.
./run.sh maze_before_small ../maze_ways/train.py $seeds device=cuda compare=2000 \
    threads=16 size=small
# Seeds that no trial of the form of the maze ran: those of `../maze_ways/runs.sh`.
fresh="../maze_ways/train.py seeds=100,101,102,103,104,105 device=cuda compare=2000"
./run.sh maze_fresh_small $fresh threads=16 marks=1 cells=1 size=small
./run.sh maze_fresh_full $fresh threads=16 marks=1 cells=1 size=full
# The chain `conflict` of Sudoku: with marks, with the sentence of the earlier lessons,
# and with marks and no state of the sites.
./run.sh marks_small marks.py size=small $seeds device=cuda
./run.sh marks_full marks.py size=full $seeds device=cuda
./run.sh sentence_small marks.py size=small seeds=0 device=cuda marks=0
./run.sh sentence_full marks.py size=full seeds=0 device=cuda marks=0
./run.sh puzzles_small marks.py size=small seeds=0,1 device=cuda alone=0
./run.sh puzzles_full marks.py size=full seeds=0 device=cuda alone=0

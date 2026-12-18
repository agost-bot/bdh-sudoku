#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The first four need no graphics
# card. The last four are the trainings of `experiments/maze_ways`, with the same
# arguments: about 45 minutes with one graphics card and 16 threads.
set -eu
cd "$(dirname "$0")"
./run.sh readers_small readers.py size=small
./run.sh readers_full readers.py size=full
./run.sh steps_small steps.py size=small counts=5,10,20,50,100,300,2000 draws=40
./run.sh steps_full steps.py size=full counts=100,250,500,1000,2000,4000 draws=40
./run.sh train_small ../maze_ways/train.py size=small seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
./run.sh train_full ../maze_ways/train.py size=full seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
./run.sh fresh_small ../maze_ways/train.py size=small seeds=100,101,102,103,104,105 \
    device=cuda compare=2000 threads=16
./run.sh fresh_full ../maze_ways/train.py size=full seeds=100,101,102,103,104,105 \
    device=cuda compare=2000 threads=16

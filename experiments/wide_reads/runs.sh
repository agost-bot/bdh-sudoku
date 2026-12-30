#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The fit of a training is on the
# graphics card, and each run of the model is on the processor.
# A run that fails ends the script.
set -eu
cd "$(dirname "$0")"
# The reads of the rule: six seeds of each task at each size.
./run.sh sat_small_wide train.py task=sat size=small reads=wide seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh sat_full_wide train.py task=sat size=full reads=wide seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh maze_small_wide train.py task=maze size=small reads=wide seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh maze_full_wide train.py task=maze size=full reads=wide seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
# The lists of the module, with the same seeds and the same acceptance.
./run.sh sat_small_own train.py task=sat size=small reads=own seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh sat_full_own train.py task=sat size=full reads=own seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh maze_small_own train.py task=maze size=small reads=own seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
./run.sh maze_full_own train.py task=maze size=full reads=own seeds=30,31,32,33,34,35 \
    device=cuda compare=2000 threads=4
# A second draw of seeds, 40 to 45, with the rule and with the lists.
./run.sh sat_small_wide_40 train.py task=sat size=small reads=wide seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh sat_full_wide_40 train.py task=sat size=full reads=wide seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh maze_small_wide_40 train.py task=maze size=small reads=wide seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh maze_full_wide_40 train.py task=maze size=full reads=wide seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh sat_small_own_40 train.py task=sat size=small reads=own seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh sat_full_own_40 train.py task=sat size=full reads=own seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh maze_small_own_40 train.py task=maze size=small reads=own seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4
./run.sh maze_full_own_40 train.py task=maze size=full reads=own seeds=40,41,42,43,44,45 \
    device=cuda compare=2000 threads=4

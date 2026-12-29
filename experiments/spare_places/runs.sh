#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The two counts need no graphics
# card: the count of the full size takes about 12 minutes with 12 processes. A run of the
# small size takes about 3 minutes with one graphics card, and a training of the chain
# `writes` of the full size about 30 minutes, with a peak near 15 GiB of its memory. A run
# that fails ends the script. A run adds its lines to its file of notes, so the files of
# notes go first.
set -eu
cd "$(dirname "$0")"
mkdir -p notes
rm -f notes/*.txt
card="device=cuda workers=12 threads=12"
# The runs.
./run.sh fit_small fit.py size=small
./run.sh fit_full fit.py size=full workers=12
./run.sh full_3_30 pool.py size=full layout=3:30 seeds=0 compare=2000 tries=2 \
    notes=notes/full_3_30.txt $card
./run.sh small_9 pool.py layout=9 seeds=0,1 compare=2000 $card
./run.sh small_2 pool.py layout=2 seeds=0,1 compare=2000 $card
./run.sh small_47 pool.py layout=47 seeds=0,1 compare=2000 $card
./run.sh small_55 pool.py layout=55 seeds=0,1 compare=2000 $card
./run.sh small_105 pool.py layout=105 seeds=0,1 compare=2000 $card
./run.sh small_113 pool.py layout=113 seeds=0,1 compare=2000 $card
./run.sh small_0 pool.py layout=0 seeds=0,1 compare=2000 $card
./run.sh small_116 pool.py layout=116 seeds=0,1 compare=2000 $card
./run.sh small_task pool.py layout=task seeds=0,1 compare=2000 $card
./run.sh small_boxes pool.py layout=boxes seeds=0,1 compare=2000 $card
./run.sh small_1 pool.py layout=1 seeds=0,1 compare=2000 $card
./run.sh small_9_spare2 pool.py layout=9 seeds=0,1 spare=2 compare=2000 $card
./run.sh small_9_pool0 pool.py layout=9 seeds=0,1 pool=0 compare=2000 $card
./run.sh small_0_pool0 pool.py layout=0 seeds=0,1 pool=0 compare=2000 $card
./run.sh full_2_30_pool0 pool.py size=full layout=2:30 seeds=0 pool=0 chains=conflict $card
./run.sh full_2_30_conflict pool.py size=full layout=2:30 seeds=0 \
    chains=conflict,naked $card
./run.sh full_4_4_conflict pool.py size=full layout=4:4 seeds=0 \
    chains=conflict,naked $card
./run.sh full_5_30_conflict pool.py size=full layout=5:30 seeds=0 \
    chains=conflict,naked $card
./run.sh full_2_30_writes pool.py size=full layout=2:30 seeds=0 chains=writes tries=1 \
    notes=notes/full_2_30_writes.txt $card
./run.sh full_5_30 pool.py size=full layout=5:30 seeds=0 compare=2000 tries=2 \
    notes=notes/full_5_30.txt $card
./run.sh full_4_4_writes pool.py size=full layout=4:4 seeds=0 chains=writes tries=1 \
    notes=notes/full_4_4_writes.txt $card

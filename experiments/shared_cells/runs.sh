#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. A training of the chain `writes` of
# the full size takes about 30 minutes with one graphics card, with a peak near 15 GiB of
# its memory. A run that fails ends the script. A run adds its lines to its file of notes,
# so the four files of notes of these runs go first, and no other file of notes.
set -eu
cd "$(dirname "$0")"
mkdir -p notes
rm -f notes/full_2_30_digits.txt notes/full_4_4_digits.txt
rm -f notes/full_2_30_units.txt notes/full_4_4_units.txt
card="device=cuda workers=12 threads=12"
# The chain `writes` alone with the sites "digits", as in `../spare_places`: the two
# layouts whose trainings gave no whole numbers there, with two seeds each.
./run.sh full_2_30_digits cells.py size=full layout=2:30 seeds=0,1 chains=writes tries=1 \
    notes=notes/full_2_30_digits.txt $card
./run.sh full_4_4_digits cells.py size=full layout=4:4 seeds=0,1 chains=writes tries=1 \
    notes=notes/full_4_4_digits.txt $card
# The three chains with the sites "units" for `writes`, and the runs of the learned model.
# The chain `writes` has one training, and each other chain as many as it has without
# the argument.
./run.sh full_2_30_units cells.py size=full layout=2:30 seeds=0,1 compare=2000 \
    tries=writes:1 notes=notes/full_2_30_units.txt sites=units $card
./run.sh full_4_4_units cells.py size=full layout=4:4 seeds=0,1 compare=2000 \
    tries=writes:1 notes=notes/full_4_4_units.txt sites=units $card

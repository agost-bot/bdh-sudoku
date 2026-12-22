#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. A training of the chain `writes` of
# the full size takes about 30 minutes with one graphics card, with a peak near 15 GiB of
# its memory. A run that fails ends the script. A run adds its lines to its file of notes,
# so the file of notes of a run goes before it, and no other file of notes.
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
# The draw: 12 layouts that no choice read, of those that fit the pool (`draw.py`). The
# layouts of the next lines are those of its log, in their order.
./run.sh draw draw.py
layouts="57:8 133:20 14:6 29:8 75:30 38:10 146:20 57:4 73:30 48:20 30:30 146:30"
# For each layout of the draw, with one seed: the three chains with the sites "units" for
# `writes`, and the runs of the learned model.
for layout in $layouts; do
    name=draw_${layout/:/_}
    rm -f notes/${name}_units.txt
    ./run.sh ${name}_units cells.py size=full layout=$layout seeds=0 compare=2000 \
        tries=writes:1 notes=notes/${name}_units.txt sites=units $card
done
# And for each, the chain `writes` alone with the sites "digits", as in `../spare_places`.
for layout in $layouts; do
    name=draw_${layout/:/_}
    rm -f notes/${name}_digits.txt
    ./run.sh ${name}_digits cells.py size=full layout=$layout seeds=0 chains=writes tries=1 \
        notes=notes/${name}_digits.txt $card
done

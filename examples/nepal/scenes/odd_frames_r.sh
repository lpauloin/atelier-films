#!/bin/zsh
# real odd frames for the fast passages of the climb and of the gate, fastest first; waits for Pokhara to finish
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
until [ -s work/3d/E_pokharab/i0094.jpg ] || [ $(date +%H%M) -gt 512 ]; do sleep 5; done
for f in R_climb.odd0 R_door.odd0 R_climb.odd1 R_door.odd1 R_climb.odd2 R_door.odd2; do [ -s work/scenes/$f.json ] || continue; [ $(date +%H%M) -gt 536 ] && echo "time limit $f" && continue; n=${f%.*}; mkdir -p work/3d/odd/$n
atelier queue blender -b -P $SCRIPTS/architecture/temple_realistic.py -- work/scenes/$f.json work/3d/odd/$n 0 1 1920 1080 14 1 > work/t/$f.log 2>&1; echo "$f $(grep -c '^FRAME' work/t/$f.log) errors $(grep -c Error work/t/$f.log) $(date +%T)"; done

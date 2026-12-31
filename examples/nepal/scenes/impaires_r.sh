#!/bin/zsh
# real odd frames for the fast passages of the climb and of the gate, fastest first; waits for Pokhara to finish
cd "$(dirname "$0")/../.."; export PROJET=$PWD
until [ -s work/3d/E_pokharab/i0094.jpg ] || [ $(date +%H%M) -gt 512 ]; do sleep 5; done
for f in R_montee.imp0 R_porte.imp0 R_montee.imp1 R_porte.imp1 R_montee.imp2 R_porte.imp2; do [ -s work/scenes/$f.json ] || continue; [ $(date +%H%M) -gt 536 ] && echo "limite $f" && continue; n=${f%.*}; mkdir -p work/3d/impaires/$n
../atelier/seul.sh blender -b -P ../atelier/blender/architecture/temple_realistic.py -- work/scenes/$f.json work/3d/impaires/$n 0 1 1920 1080 14 1 > work/t/$f.log 2>&1; echo "$f $(grep -c '^IMAGE' work/t/$f.log) erreurs $(grep -c Error work/t/$f.log) $(date +%T)"; done

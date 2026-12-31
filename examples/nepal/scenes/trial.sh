#!/bin/zsh
# trial.sh SCENE frame,frame…: test frames at 640x360
cd "$(dirname "$0")/../.."; n=$1; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)'); python -c "
import json,sys;d=json.load(open('work/scenes/$n.json'));d['images']=[int(x) for x in '$2'.split(',')];json.dump(d,open('work/t/$n.json','w'))"
case $n in R_*) s=architecture/temple_realistic.py;; V_*) s=terrain/real_terrain.py;; O_*) s=terrain/scale_model.py;; C_*) s=architecture/temple_realistic.py;; *) s=terrain/real_terrain.py;; esac
rm -rf work/t/$n; atelier queue blender -b -P $SCRIPTS/$s -- work/t/$n.json work/t/$n 0 1 640 360 16 > work/t/$n.log 2>&1; echo "$n $?"; grep -E "Error|, line " work/t/$n.log | cut -c1-200 | tail -4

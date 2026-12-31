#!/bin/zsh
# impaires.sh SCENE…: renders the odd frames (no interpolated frame), in chunks of 60; resumes at the first gap
cd "$(dirname "$0")/../.."; export PROJET=$PWD
for n in "$@"; do N=$(../.venv/bin/python -c "import json;print(int(json.load(open('work/scenes/$n.json'))['camera'][-1][0])+1)")
for ((a=1;a<N;a+=60)); do b=$((a+59)); [ $b -gt $N ] && b=$N; k=$a; while [ $k -lt $b -a -s work/3d/$n/i$(printf %04d $k).jpg ]; do k=$((k+2)); done; [ $k -ge $b ] && continue
../atelier/seul.sh blender -b -P ../atelier/blender/terrain/real_terrain.py -- work/scenes/$n.json work/3d/$n $k $b 1920 1080 22 2 > work/t/$n.i$a.log 2>&1; echo "$n impaires $a $(grep -c Saved work/t/$n.i$a.log) $(grep -c Error work/t/$n.i$a.log)"; done; echo "$n $(ls work/3d/$n | wc -l) images sur $N $(date +%T)"; done

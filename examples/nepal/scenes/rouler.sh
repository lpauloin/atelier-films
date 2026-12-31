#!/bin/zsh
# rouler.sh SCENE [frames A to B]: renders at 1280x720 in chunks of 60, resumes where it stopped
cd "$(dirname "$0")/../.."; n=$1; D=${ROUT:-work/3d}; N=$(../.venv/bin/python -c "import json;print(int(json.load(open('work/scenes/$n.json'))['camera'][-1][0])+1)"); case $n in P_*) s=architecture/suspension_bridge.py;; V_*) s=terrain/real_terrain.py;; *) s=architecture/temple_realistic.py;; esac; mkdir -p $D/$n
for ((a=0;a<N;a+=60)); do b=$((a+60)); [ $b -gt $N ] && b=$N; q=$(( (b-1)/2*2 )); f=$D/$n/i$(printf %04d $q).jpg; [ -s $f ] && continue; a0=$a; while [ -s $D/$n/i$(printf %04d $a).jpg -a -s $D/$n/i$(printf %04d $((a0+2))).jpg ]; do a0=$((a0+2)); done
../atelier/seul.sh blender -b -P ../atelier/blender/$s -- work/scenes/$n.json $D/$n $a0 $b ${RL:-1920} ${RH:-1080} ${RN:-22} 2 > work/t/$n.$a.log 2>&1; echo "$n $a $(grep -o 'IMAGE.*' work/t/$n.$a.log | tail -1) $(grep -c Error work/t/$n.$a.log)"; done; echo "$n fini $(ls $D/$n | wc -l)"

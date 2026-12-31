#!/bin/zsh
# exact.sh: renders the exact frames of the fast flights (E_*), in chunks of 60; nothing new starts after 5:38 am
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
for n in E_town2b E_bus2 E_pokharab E_bus1; do N=$(wc -l < work/scenes/$n.txt); N=$((N+1)); mkdir -p work/3d/$n
for p in 1 2; do for ((a=0;a<N;a+=60)); do b=$((a+60)); [ $b -gt $N ] && b=$N; k=$a; while [ $k -lt $b -a -s work/3d/$n/i$(printf %04d $k).jpg ]; do k=$((k+1)); done; [ $k -ge $b ] && continue
h=$(date +%H%M); [ $h -gt 538 -a $h -lt 2000 ] && echo "time limit $n $a" && continue
atelier queue blender -b -P $SCRIPTS/terrain/real_terrain.py -- work/scenes/$n.json work/3d/$n $k $b 1920 1080 22 1 > work/t/$n.$a.log 2>&1; echo "$n $a $(grep -c '^FRAME' work/t/$n.$a.log) errors $(grep -c Error work/t/$n.$a.log) $(date +%T)"; done; done; done

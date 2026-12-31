#!/bin/zsh
# flights2.sh scene:end …: flights in the shared style, every other frame, can be restarted (work/3d/W_*)
cd "$(dirname "$0")/../.."; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
for q in $@; do n=${q%:*}; f=${q#*:}; [ -f work/3d/W_$n/i$(printf %04d $((f-2))).jpg ] || atelier queue blender -b -P $SCRIPTS/terrain/real_terrain.py -- work/scenes/V_$n.json work/3d/W_$n 0 $f 960 540 16 2 > work/t/W_$n.r.log 2>&1; echo "$n $? $(date +%H:%M)"; done

#!/bin/zsh
# all the flights, every other frame, can be restarted (work/3d/V_*)
cd "$(dirname "$0")/../.."; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
r(){ ls work/3d/V_$1/i$(printf %04d $4).jpg >/dev/null 2>&1 || atelier queue blender -b -P $SCRIPTS/terrain/real_terrain.py -- work/scenes/V_$1.json work/3d/V_$1 $2 $3 960 540 16 2 > work/t/V_$1.r.log 2>&1; echo "$1 $? $(date +%H:%M)"; }
r town 250 454 452; r departure 0 260 258; r landruk 0 64 62; r chhomrong 0 152 150; r himalaya 0 166 164; r abc 0 166 164; r ghandruk 0 224 222; r pokhara 0 156 154; r town2 0 146 144; r end 0 134 132

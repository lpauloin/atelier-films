#!/bin/zsh
# placed_bus.sh: renders again the frames listed by place_bus.py (bus set exactly on the roadway), scenarios BE_* and BV_*
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
for f in BE_town2b BE_bus1 BE_bus2 BE_pokharab BV_town2b BV_bus2; do mkdir -p work/3d/$f; atelier queue blender -b -P $SCRIPTS/terrain/real_terrain.py -- work/scenes/$f.json work/3d/$f 0 1 1920 1080 22 1 > work/t/$f.log 2>&1; echo "$f $(grep -c '^FRAME' work/t/$f.log) errors $(grep -c Error work/t/$f.log) $(date +%T)"; done

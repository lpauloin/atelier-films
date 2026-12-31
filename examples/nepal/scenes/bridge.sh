#!/bin/zsh
cd "$(dirname "$0")/../.."
export ATELIER_PROJECT=$PWD; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
# the bridge: transparent PNG frames
atelier queue blender -b -P $SCRIPTS/architecture/suspension_bridge.py -- ${1:-work/scenes/P_bridge.json} ${2:-work/3d/P_bridge} 0 ${3:-205} ${4:-1280} ${5:-720} 32 2 > work/t/P_bridge.log 2>&1
grep -E "Error|, line" work/t/P_bridge.log | head -3; ls ${2:-work/3d/P_bridge} | wc -l

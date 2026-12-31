#!/bin/zsh
cd "$(dirname "$0")/../.."
export PROJET=$PWD
# the bridge: transparent PNG frames
../atelier/seul.sh blender -b -P ../atelier/blender/architecture/suspension_bridge.py -- ${1:-work/scenes/P_pont.json} ${2:-work/3d/P_pont} 0 ${3:-205} ${4:-1280} ${5:-720} 32 2 > work/t/P_pont.log 2>&1
grep -E "Error|, line" work/t/P_pont.log | head -3; ls ${2:-work/3d/P_pont} | wc -l

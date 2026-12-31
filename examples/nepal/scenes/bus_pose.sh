#!/bin/zsh
cd "$(dirname "$0")/../.."; export PROJET=$PWD
for f in BE_ville2b BE_bus1 BE_bus2 BE_pokharab BV_ville2b BV_bus2; do mkdir -p work/3d/$f; ../atelier/seul.sh blender -b -P ../atelier/blender/terrain/real_terrain.py -- work/scenes/$f.json work/3d/$f 0 1 1920 1080 22 1 > work/t/$f.log 2>&1; echo "$f $(grep -c '^IMAGE' work/t/$f.log) erreurs $(grep -c Error work/t/$f.log) $(date +%T)"; done

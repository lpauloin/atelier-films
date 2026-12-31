#!/bin/zsh
# plateau.sh [width height samples]: renders the five parts of the game of the goose in short slices (resumes where it was)
cd "$(dirname "$0")"; W=${1:-1280}; H=${2:-720}; E=${3:-32}
for k in p1 p2 p3 p4 p5; do n=$(../.venv/bin/python -c "import json;print(json.load(open('work/viet_b/$k.json'))['n'])"); for ((i=0;i<n;i+=150)); do ./tour.sh blender -b -P ../atelier/blender/maps/board_game.py -- work/viet_b/$k.json work/viet_b/${k}_img $W $H $i $((i+150)) $E 2>&1 | grep -iE "error|traceback"; done; echo $k $(ls work/viet_b/${k}_img | wc -l) / $n; done

#!/bin/zsh
# board.sh [width height samples]: renders the five games of the game of the goose in short slices (resumes where it was)
cd "$(dirname "$0")"; W=${1:-1280}; H=${2:-720}; E=${3:-32}
SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
for k in p1 p2 p3 p4 p5; do n=$(python -c "import json;print(json.load(open('work/painted_poster/$k.json'))['n'])"); for ((i=0;i<n;i+=150)); do ./turn.sh blender -b -P $SCRIPTS/maps/board_game.py -- work/painted_poster/$k.json work/painted_poster/${k}_img $W $H $i $((i+150)) $E 2>&1 | grep -iE "error|traceback"; done; echo $k $(ls work/painted_poster/${k}_img | wc -l) / $n; done

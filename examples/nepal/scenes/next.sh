#!/bin/zsh
# suite.sh: waits for the first queue, then renders the rest
cd "$(dirname "$0")/../.."; export PROJET=$PWD
while pgrep -f "file.sh V_bus1" >/dev/null; do sleep 10; done
work/scenes/file.sh V_landrukb V_ghandrukb V_pokharab V_ville2b
work/scenes/pont.sh
../.venv/bin/python suites_nepal.py V_bus1 && ../.venv/bin/python work/scenes/rouleaux.py
work/scenes/file.sh R_ville R_montee R_porte R_moulin2 R_moulin1

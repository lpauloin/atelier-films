#!/bin/zsh
# nuit1.sh: all the flights at 1920x1080
cd "$(dirname "$0")/../.."; export PROJET=$PWD
while pgrep -f "file.sh V_pokharab" >/dev/null; do sleep 3; done
work/scenes/file.sh V_bus1 V_bus2 V_ville2b

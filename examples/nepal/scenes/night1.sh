#!/bin/zsh
# night1.sh: all the flights at 1920x1080
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
while pgrep -f "queue.sh V_pokharab" >/dev/null; do sleep 3; done
work/scenes/queue.sh V_bus1 V_bus2 V_town2b

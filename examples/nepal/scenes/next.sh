#!/bin/zsh
# next.sh: waits for the first queue, then renders the rest
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
while pgrep -f "queue.sh V_bus1" >/dev/null; do sleep 10; done
work/scenes/queue.sh V_landrukb V_ghandrukb V_pokharab V_town2b
work/scenes/bridge.sh
python sequences_nepal.py V_bus1 && python work/scenes/scrolls.py
work/scenes/queue.sh R_town R_climb R_door R_wheel2 R_wheel1

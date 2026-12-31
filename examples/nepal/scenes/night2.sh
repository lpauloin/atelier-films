#!/bin/zsh
# night2.sh: walking flights, then the bridge, at 1920x1080
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
while pgrep -f "night1.sh" >/dev/null; do sleep 3; done
work/scenes/queue.sh V_landrukb V_chhomrongb V_himalayab V_abcb

#!/bin/zsh
# nuit2.sh: walking flights, then the bridge, at 1920x1080
cd "$(dirname "$0")/../.."; export PROJET=$PWD
while pgrep -f "nuit1.sh" >/dev/null; do sleep 3; done
work/scenes/file.sh V_landrukb V_chhomrongb V_himalayab V_abcb

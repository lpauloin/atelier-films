#!/bin/zsh
# bus.sh: Pokhara first, then a check run, then the three other legs
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
work/scenes/queue.sh V_pokharab

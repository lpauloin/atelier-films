#!/bin/zsh
# night3.sh: checks the flights and builds their sequences as soon as they are ready, then gate and prayer wheels at 1920x1080 in work/3d/HD (the old ones stay as a fallback)
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
ready(){ for e in 1 2 3; do python work/scenes/black_frames.py $1 && break; work/scenes/run.sh $1; done; python sequences_nepal.py $1; echo "$1 sequence $(ls visuals/sequences/$1 | wc -l) $(date +%T)"; }
full(){ N=$(python -c "import json;print(int(json.load(open('work/scenes/$1.json'))['camera'][-1][0])//2+1)"); while [ $(ls work/3d/$1 2>/dev/null | wc -l) -lt $N ]; do sleep 5; done; sleep 2; }
for n in V_bus1 V_bus2 V_town2b V_landrukb V_chhomrongb V_himalayab V_abcb; do full $n; ready $n; if [ $n = V_bus1 ]; then python work/scenes/scrolls.py; fi; done
export ROUT=work/3d/HD RN=14
for n in R_door R_wheel1 R_climb R_wheel2 R_town; do [ $(date +%H%M) -gt 415 -a $(date +%H) -lt 20 ] && echo "time limit, $n stays in 720p" && continue; work/scenes/run.sh $n; python work/scenes/black_frames.py $n || work/scenes/run.sh $n; echo "$n HD $(date +%T)"; done

#!/bin/zsh
# night5.sh: night4 again, the bus legs rendered once more in another order before their odd frames, then gate and prayer wheels at 1920x1080 (work/3d/HD)
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
full(){ N=$(python -c "import json;print(int(json.load(open('work/scenes/$1.json'))['camera'][-1][0])//2+1)"); while [ $(ls work/3d/$1 2>/dev/null | wc -l) -lt $N ]; do sleep 5; done; sleep 2; }
for n in V_landrukb V_chhomrongb V_himalayab V_abcb; do full $n; for e in 1 2 3; do python work/scenes/black_frames.py $n && break; work/scenes/run.sh $n; done; python sequences_nepal.py $n; echo "$n sequence $(date +%T)"; done
python sequences_nepal.py trails
for n in V_bus2 V_town2b V_bus1 V_pokharab; do work/scenes/run.sh $n; work/scenes/odd_frames.sh $n; for e in 1 2 3; do python work/scenes/black_frames.py $n && break; work/scenes/run.sh $n; work/scenes/odd_frames.sh $n; done; python sequences_nepal.py $n; echo "$n sequence complete $(ls visuals/sequences/$n | wc -l) $(date +%T)"; done
python work/scenes/scrolls.py
export ROUT=work/3d/HD RN=14
for n in R_door R_wheel1 R_climb R_wheel2 R_town; do [ $(date +%H%M) -gt 400 -a $(date +%H) -lt 20 ] && echo "time limit, $n stays in 720p" && continue; work/scenes/run.sh $n; python work/scenes/black_frames.py $n || work/scenes/run.sh $n; echo "$n HD $(date +%T)"; done

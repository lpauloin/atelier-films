#!/bin/zsh
# nuit3.sh: checks the flights and builds their sequences as soon as they are ready, then gate and prayer wheels at 1920x1080 in work/3d/HD (the old ones stay as a fallback)
cd "$(dirname "$0")/../.."; export PROJET=$PWD; PY=../.venv/bin/python
pret(){ for e in 1 2 3; do $PY work/scenes/noires.py $1 && break; work/scenes/rouler.sh $1; done; $PY suites_nepal.py $1; echo "$1 suite $(ls visuels/suites/$1 | wc -l) $(date +%T)"; }
plein(){ N=$($PY -c "import json;print(int(json.load(open('work/scenes/$1.json'))['camera'][-1][0])//2+1)"); while [ $(ls work/3d/$1 2>/dev/null | wc -l) -lt $N ]; do sleep 5; done; sleep 2; }
for n in V_bus1 V_bus2 V_ville2b V_landrukb V_chhomrongb V_himalayab V_abcb; do plein $n; pret $n; if [ $n = V_bus1 ]; then $PY work/scenes/rouleaux.py; fi; done
export ROUT=work/3d/HD RN=14
for n in R_porte R_moulin1 R_montee R_moulin2 R_ville; do [ $(date +%H%M) -gt 415 -a $(date +%H) -lt 20 ] && echo "heure limite, $n reste en 720p" && continue; work/scenes/rouler.sh $n; $PY work/scenes/noires.py $n || work/scenes/rouler.sh $n; echo "$n HD $(date +%T)"; done

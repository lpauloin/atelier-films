#!/bin/zsh
# nuit4.sh: replaces nuit3. Checked walking flights, then the odd frames of the bus legs, then gate and prayer wheels at 1920x1080 (work/3d/HD)
cd "$(dirname "$0")/../.."; export PROJET=$PWD; PY=../.venv/bin/python
plein(){ N=$($PY -c "import json;print(int(json.load(open('work/scenes/$1.json'))['camera'][-1][0])//2+1)"); while [ $(ls work/3d/$1 2>/dev/null | wc -l) -lt $N ]; do sleep 5; done; sleep 2; }
for n in V_landrukb V_chhomrongb V_himalayab V_abcb; do plein $n; for e in 1 2 3; do $PY work/scenes/noires.py $n && break; work/scenes/rouler.sh $n; done; $PY suites_nepal.py $n; echo "$n suite $(date +%T)"; done
$PY suites_nepal.py chemins
for n in V_bus2 V_ville2b V_bus1 V_pokharab; do work/scenes/rouler.sh $n; work/scenes/impaires.sh $n; for e in 1 2 3; do $PY work/scenes/noires.py $n && break; work/scenes/rouler.sh $n; work/scenes/impaires.sh $n; done; $PY suites_nepal.py $n; echo "$n suite complete $(ls visuels/suites/$n | wc -l) $(date +%T)"; done
$PY work/scenes/rouleaux.py
export ROUT=work/3d/HD RN=14
for n in R_porte R_moulin1 R_montee R_moulin2 R_ville; do [ $(date +%H%M) -gt 400 -a $(date +%H) -lt 20 ] && echo "heure limite, $n reste en 720p" && continue; work/scenes/rouler.sh $n; $PY work/scenes/noires.py $n || work/scenes/rouler.sh $n; echo "$n HD $(date +%T)"; done

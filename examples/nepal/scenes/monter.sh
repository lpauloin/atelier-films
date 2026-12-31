#!/bin/zsh
# after vols.sh: image sequences, backgrounds, scene depth maps, montage
cd "$(dirname "$0")/../.."; while pgrep -f work/scenes/vols2.sh >/dev/null; do sleep 5; done; export PROJET=$PWD; PY=../.venv/bin/python; S=../atelier/seul.sh
for g in "V_depart V_landruk" "V_chhomrong V_himalaya" "V_abc V_ghandruk" "V_pokhara V_ville2" "V_fin"; do for n in ${=g}; do $PY suites_nepal.py $n & done; wait; done
$PY suites_nepal.py fonds; ATELIER_FILE=carte $S $PY -c "import sys;sys.path.insert(0,'../atelier');sys.path.insert(0,'.');import projet,voyage,passages;passages.preparer(voyage.film());print('profondeurs ok')" 2>&1 | tail -1
$S $PY ../atelier/montage.py --apercu --film voyage --sortie "$PWD/work/voyage.mp4" 2>&1 | tail -4

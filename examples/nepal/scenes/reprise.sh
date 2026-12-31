#!/bin/zsh
cd "$(dirname "$0")/../.."; export PROJET=$PWD
../atelier/seul.sh blender -b -P ../atelier/blender/terrain/real_terrain.py -- work/scenes/V_abc.json work/3d/W_abc2 0 166 960 540 16 2 > work/t/W_abc2.r.log 2>&1; ls work/3d/W_abc2 | wc -l; date +%H:%M
sed -i '' 's#leve(lire("work/3d/W_"+n))#leve(lire("work/3d/W_"+n+("2" if n=="abc" else "")))#' suites_nepal.py
../.venv/bin/python suites_nepal.py V_abc & ../.venv/bin/python suites_nepal.py V_fin & wait
../atelier/seul.sh ../.venv/bin/python ../atelier/montage.py --apercu --film voyage --sortie "$PWD/work/voyage.mp4" 2>&1 | tail -1
../.venv/bin/python work/t/relire_v.py > work/t/relu/r.txt 2>&1 & ../.venv/bin/python work/t/passes.py; wait; cat work/t/relu/r.txt; date +%H:%M

#!/bin/zsh
# monter.sh: 720p montage, then review; stops if the montage fails
cd "$(dirname "$0")/../.."; export PROJET=$PWD; setopt pipefail
caffeinate -i ../atelier/seul.sh ../.venv/bin/python ../atelier/montage.py --apercu --film voyage --sortie "$PWD/work/voyage_n.mp4" > work/t/montage.log 2>&1 || { echo ECHEC; tail -4 work/t/montage.log; exit 1; }
mv work/voyage_n.mp4 work/voyage.mp4; date +%T; ../.venv/bin/python work/t/relire_v.py

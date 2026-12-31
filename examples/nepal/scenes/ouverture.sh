#!/bin/zsh
cd "$(dirname "$0")/../.."; export PROJET=$PWD; work/scenes/vols2.sh ville:454 && ../.venv/bin/python suites_nepal.py V_ville
../atelier/seul.sh ../.venv/bin/python ../atelier/montage.py --apercu --film intro --sortie "$PWD/work/intro2.mp4" 2>&1 | tail -2
ffmpeg -v error -y -i work/intro2.mp4 -c:v h264_videotoolbox -b:v 8M -pix_fmt yuv420p -c:a copy -movflags +faststart intro_apercu2.mp4; ls -la intro_apercu2.mp4

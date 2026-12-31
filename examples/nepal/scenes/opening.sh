#!/bin/zsh
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; work/scenes/flights2.sh town:454 && python sequences_nepal.py V_town
atelier queue python -m atelier.core.montage --preview --montage intro --output "$PWD/work/intro2.mp4" 2>&1 | tail -2
ffmpeg -v error -y -i work/intro2.mp4 -c:v h264_videotoolbox -b:v 8M -pix_fmt yuv420p -c:a copy -movflags +faststart intro_preview2.mp4; ls -la intro_preview2.mp4

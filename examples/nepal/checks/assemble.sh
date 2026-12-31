#!/bin/zsh
# assemble.sh: 720p montage, then review; stops if the montage fails
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; setopt pipefail
caffeinate -i atelier queue python -m atelier.core.montage --preview --montage journey --output "$PWD/work/journey_n.mp4" > work/t/montage.log 2>&1 || { echo FAILED; tail -4 work/t/montage.log; exit 1; }
# review_v.py: the review script of the film, not kept in these examples
mv work/journey_n.mp4 work/journey.mp4; date +%T; python work/t/review_v.py

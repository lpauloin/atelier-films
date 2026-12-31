#!/bin/zsh
# after flights.sh: image sequences, backdrops, scene depth maps, montage
cd "$(dirname "$0")/../.."; while pgrep -f work/scenes/flights2.sh >/dev/null; do sleep 5; done; export ATELIER_PROJECT=$PWD
for g in "V_departure V_landruk" "V_chhomrong V_himalaya" "V_abc V_ghandruk" "V_pokhara V_town2" "V_end"; do for n in ${=g}; do python sequences_nepal.py $n & done; wait; done
python sequences_nepal.py backdrops; ATELIER_QUEUE=gpu atelier queue python -c "from atelier import project;from atelier.core import transitions;import journey;transitions.prepare(journey.film());print('depths ok')" 2>&1 | tail -1
atelier queue python -m atelier.core.montage --preview --montage journey --output "$PWD/work/journey.mp4" 2>&1 | tail -4

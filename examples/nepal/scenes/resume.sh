#!/bin/zsh
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD; SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
atelier queue blender -b -P $SCRIPTS/terrain/real_terrain.py -- work/scenes/V_abc.json work/3d/W_abc2 0 166 960 540 16 2 > work/t/W_abc2.r.log 2>&1; ls work/3d/W_abc2 | wc -l; date +%H:%M
sed -i '' 's#lift(read_frames("work/3d/W_"+n))#lift(read_frames("work/3d/W_"+n+("2" if n=="abc" else "")))#' sequences_nepal.py
python sequences_nepal.py V_abc & python sequences_nepal.py V_end & wait
atelier queue python -m atelier.core.montage --preview --montage journey --output "$PWD/work/journey.mp4" 2>&1 | tail -1
# review_v.py and passes.py: review scripts of the film, not kept in these examples
python work/t/review_v.py > work/t/review/r.txt 2>&1 & python work/t/passes.py; wait; cat work/t/review/r.txt; date +%H:%M

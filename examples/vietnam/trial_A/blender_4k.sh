#!/bin/zsh
# blender_4k.sh [frames per slice] [pause in s]: rice paddy (210 frames) then lanterns (330) at 3840 x 2160, 24 samples + denoising.
# Resumes where the render stopped: a slice whose frames all exist is skipped. Each slice goes through the job queue (atelier queue).
cd "$(dirname "$0")"; step=${1:-6}; pause=${2:-25}; BL=/Applications/Blender.app/Contents/MacOS/Blender
SCRIPTS=$(python -c 'from atelier import paths; print(paths.BLENDER)')
one() { # scene folder total arguments…
  s=$1; d=visuals/$2; n=$3; shift 3
  for ((i=0;i<n;i+=step)); do f=$((i+step)); [ $f -gt $n ] && f=$n; m=0; for ((j=i;j<f;j++)); do [ -s $d/$(printf %04d $j).jpg ] || m=1; done
    [ $m = 0 ] && continue
    atelier queue $BL -b -P $SCRIPTS/$s.py -- $d 3840 2160 $i $f $n 24 "$@" 2>&1 | grep -E "Error|Saved"; sleep $pause; done
  echo "${d:t}: $(ls $d | wc -l) frames out of $n"; }
one nature/rice_paddy rice_paddy_4k 210 work/plots/*.jpg
one lanterns/river_lanterns lanterns_4k 330 visuals/night.png work/portraits/*.jpg

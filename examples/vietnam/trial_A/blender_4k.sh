#!/bin/zsh
# blender_4k.sh [frames per slice] [pause in s]: rice field (210 frames) then lanterns (330) at 3840 x 2160, 24 samples + denoising.
# Resumes where the render stopped: a slice whose frames all exist is skipped. Each slice goes through the atelier/seul.sh lock.
cd "$(dirname "$0")"; pas=${1:-6}; pause=${2:-25}; BL=/Applications/Blender.app/Contents/MacOS/Blender
une() { # scene folder total arguments…
  s=$1; d=visuels/$2; n=$3; shift 3
  for ((i=0;i<n;i+=pas)); do f=$((i+pas)); [ $f -gt $n ] && f=$n; m=0; for ((j=i;j<f;j++)); do [ -s $d/$(printf %04d $j).jpg ] || m=1; done
    [ $m = 0 ] && continue
    zsh ../atelier/seul.sh $BL -b -P ../atelier/blender/$s.py -- $d 3840 2160 $i $f $n 24 "$@" 2>&1 | grep -E "Error|Saved"; sleep $pause; done
  echo "${d:t} : $(ls $d | wc -l) images sur $n"; }
une nature/rice_paddy riziere_4k 210 work/parcelles/*.jpg
une lanterns/river_lanterns lanternes_4k 330 visuels/nuit.png work/portraits/*.jpg

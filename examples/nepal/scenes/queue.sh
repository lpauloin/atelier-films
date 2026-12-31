#!/bin/zsh
# queue.sh: the whole render queue, one scene after the other (a single Blender at a time); resumes where it stopped
cd "$(dirname "$0")/../.."; export ATELIER_PROJECT=$PWD
for n in "$@"; do work/scenes/run.sh $n; case $n in V_*) for e in 1 2; do python work/scenes/black_frames.py $n && break; work/scenes/run.sh $n; done;; esac; done

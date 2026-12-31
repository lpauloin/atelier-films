#!/bin/zsh
# file.sh: the whole render queue, one scene after the other (a single Blender at a time); resumes where it stopped
cd "$(dirname "$0")/../.."; export PROJET=$PWD
for n in "$@"; do work/scenes/rouler.sh $n; case $n in V_*) for e in 1 2; do ../.venv/bin/python work/scenes/noires.py $n && break; work/scenes/rouler.sh $n; done;; esac; done

#!/bin/zsh
# tour.sh command…: watches for the end of the running render, takes its turn through ../atelier/seul.sh, then lets the others go first (5 s) before returning
cd "$(dirname "$0")"; while [ -d /tmp/atelier_seul ] && kill -0 $(cat /tmp/atelier_seul/pid 2>/dev/null) 2>/dev/null; do sleep .03; done
../atelier/seul.sh "$@"; r=$?; sleep 5; exit $r

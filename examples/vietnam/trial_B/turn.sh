#!/bin/zsh
# turn.sh command…: runs the command through the job queue (`atelier queue`: one graphics-card job at a time, fair turns between films),
# then lets the others go first (5 s) before returning. The queue itself waits for the end of the running render: there is no lock to watch any more.
cd "$(dirname "$0")"; atelier queue "$@"; r=$?; sleep 5; exit $r

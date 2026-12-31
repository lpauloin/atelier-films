#!/bin/zsh
cd "$(dirname "$0")/../.."; while pgrep -f work/scenes/ouverture.sh >/dev/null; do sleep 5; done
work/scenes/vols2.sh landruk:222 chhomrong:152 himalaya:166 abc:166 depart:260 ghandruk:224 pokhara:156 ville2:146 fin:568; work/scenes/monter.sh

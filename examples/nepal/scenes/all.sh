#!/bin/zsh
cd "$(dirname "$0")/../.."; while pgrep -f work/scenes/opening.sh >/dev/null; do sleep 5; done
work/scenes/flights2.sh landruk:222 chhomrong:152 himalaya:166 abc:166 departure:260 ghandruk:224 pokhara:156 town2:146 end:568; work/scenes/assemble.sh

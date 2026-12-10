#!/bin/sh
set -eu
cd "$(dirname "$0")/linear/results"
ffmpeg -v error -y -i compression.mp4 -filter_complex \
  'fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer' \
  -loop 0 compression.gif

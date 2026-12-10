#!/bin/sh
set -eu
cd "$(dirname "$0")/results"
if [ "${1:-}" = "--hyper" ]; then cd hyper; fi
if [ "${1:-}" = "--condensed" ]; then cd hyper/condensed; fi
ffmpeg -v error -y -i compression.mp4 -filter_complex \
  'fps=4,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer' \
  -loop 0 compression.gif

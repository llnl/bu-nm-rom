#!/usr/bin/env bash
# Rebuild the inline README previews from the seven selected MP4s.
set -euo pipefail
cd "$(dirname "$0")"
for video in tracer/results/*.mp4 vortex/results/*.mp4 density_current/results/*.mp4 density_current/results/wall/optimized/Wall-impact.mp4; do
    gif="${video%.mp4}.gif"
    echo "Rendering $gif"
    ffmpeg -nostdin -hide_banner -loglevel error -y -i "$video" \
        -filter_complex 'fps=8,scale=896:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' \
        -loop 0 "$gif"
done

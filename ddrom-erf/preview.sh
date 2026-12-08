#!/usr/bin/env bash
# Convert locally rendered MP4s into the seven tracked README previews.
set -euo pipefail
cd "$(dirname "$0")"
preview() {
    local video="$1.mp4" gif="$2.gif"
    if [[ ! -f "$video" ]]; then
        echo "Missing $video. Run the movie commands in ddrom-erf/README.md first." >&2
        exit 1
    fi
    echo "Rendering $gif"
    ffmpeg -nostdin -hide_banner -loglevel error -y -i "$video" \
        -filter_complex 'fps=8,scale=896:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' \
        -loop 0 "$gif"
}
for stem in ERF-DD-FEM ERF-DD-FEM-Scaleup ERF-DD-FEM-Long; do
    preview "tracer/$stem" "tracer/results/$stem"
done
for stem in ERF-DD-FEM-Vortex-Local ERF-DD-FEM-Vortex-Mixed; do
    preview "vortex/$stem" "vortex/results/$stem"
done
preview density_current/Density-Current-Hyper-Grids density_current/results/Density-Current-Hyper-Grids
preview density_current/wall_output/optimized/Wall-impact density_current/results/wall/optimized/Wall-impact

"""Depth-buffer rasterization for the solver figures."""

import numpy as np
from numba import njit

PALETTE = np.array([[97, 153, 171], [170, 188, 197]], np.float64)


@njit
def raster(screen, depth, faces, colors, w, h, show_edges):
    canvas = np.full((h, w, 3), 255, np.uint8)
    zbuf = np.full((h, w), -1e30)
    for f in range(len(faces)):
        for t in range(2):
            i = faces[f, 0]
            j = faces[f, 1 + t]
            k = faces[f, 2 + t]
            # Quad triangles (0,1,2) and (0,2,3).
            x0, y0 = screen[i]
            x1, y1 = screen[j]
            x2, y2 = screen[k]
            den = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(den) < 1e-8:
                continue
            for sy in range(
                max(0, int(np.floor(min(y0, y1, y2)))),
                min(h, int(np.ceil(max(y0, y1, y2))) + 1),
            ):
                for sx in range(
                    max(0, int(np.floor(min(x0, x1, x2)))),
                    min(w, int(np.ceil(max(x0, x1, x2))) + 1),
                ):
                    px = sx + 0.5 - x0
                    py = sy + 0.5 - y0
                    b = (px * (y2 - y0) - py * (x2 - x0)) / den
                    c = ((x1 - x0) * py - (y1 - y0) * px) / den
                    a = 1 - b - c
                    if a < 0 or b < 0 or c < 0:
                        continue
                    dep = a * depth[i] + b * depth[j] + c * depth[k]
                    if dep < zbuf[sy, sx]:
                        continue
                    zbuf[sy, sx] = dep
                    edge = 0.82 if show_edges and min(a, b, c) < 0.037 else 1.0
                    for col in range(3):
                        canvas[sy, sx, col] = min(255, colors[f, col] * edge)
    return canvas

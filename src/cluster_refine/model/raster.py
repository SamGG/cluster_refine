"""Cells drawn as an image, and polygon gates."""
from __future__ import annotations

import numpy as np


def pixels(xs: np.ndarray, ys: np.ndarray, rect, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The cells that fall in a w x h image covering rect = (x0, y0, x1, y1), row 0 at y0: keep, their indices
    (in xs), and pix, the pixel of each of them. Cells with NaN coordinates never fall in the image."""
    x0, y0, x1, y1 = rect
    ix = (xs - np.float32(x0)) * np.float32(w / (x1 - x0))
    iy = (ys - np.float32(y0)) * np.float32(h / (y1 - y0))
    keep = np.flatnonzero((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h))
    pix = iy[keep].astype(np.int32) * w + ix[keep].astype(np.int32)
    return keep, pix


def raster(xs: np.ndarray, ys: np.ndarray, rect, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Map cells to the pixels of a w x h image covering rect = (x0, y0, x1, y1); row 0 is at y0.

    Returns owner, the index (in xs) of the cell drawn in each pixel, -1 where none (the last cell wins: draw
    in a random order so that overlaps are fair), and pix, the pixel of every cell that falls in the image.
    Cells with NaN coordinates are never drawn."""
    keep, pix = pixels(xs, ys, rect, w, h)
    owner = np.full(w * h, -1, np.int32)
    owner[pix] = keep
    return owner, pix


def box_sum(a: np.ndarray, width: int) -> np.ndarray:
    """Sum of every width x width square centred on each pixel (cut at the borders)."""
    h, w = a.shape
    r0, r1 = width // 2, width - width // 2
    c = np.zeros((h + 1, w + 1), np.float64)
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(h) - r0, 0, h)
    y1 = np.clip(np.arange(h) + r1, 0, h)
    x0 = np.clip(np.arange(w) - r0, 0, w)
    x1 = np.clip(np.arange(w) + r1, 0, w)
    out = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
    return out.astype(np.float32)


def blend(pix: np.ndarray, rgb: np.ndarray, under: np.ndarray, w: int, h: int, alpha: float,
          width: int = 1) -> np.ndarray:
    """Colours of cells blended over an image, whatever their drawing order.

    pix: the pixel of each cell; rgb: its colour (n x 3); under: the image below (w*h x 4, uint8). Each pixel
    takes the mean colour of its cells with the opacity 1 - (1 - alpha)^n for n cells: one cell gives alpha,
    a dense pixel tends to the plain colour. width > 1: each cell covers a width x width square (enlarged dots).
    Returns a new w*h x 4 uint8 image; pixels without cells keep the image below."""
    out = under.copy()
    if not len(pix):
        return out
    size = w * h
    n = np.bincount(pix, minlength=size).astype(np.float64)
    sums = [np.bincount(pix, weights=rgb[:, k].astype(np.float64), minlength=size) for k in range(3)]
    if width > 1:
        n = box_sum(n.reshape(h, w), width).ravel().astype(np.float64)
        sums = [box_sum(s.reshape(h, w), width).ravel().astype(np.float64) for s in sums]
    on = np.flatnonzero(n > 0.5)
    k = n[on]
    a = 1.0 - (1.0 - float(alpha)) ** k
    base = under[on, :3].astype(np.float64)
    mean = np.stack([s[on] / k for s in sums], axis=1)
    out[on, :3] = np.clip(np.rint(base * (1 - a[:, None]) + mean * a[:, None]), 0, 255).astype(np.uint8)
    return out


def dilate(img: np.ndarray, r: int = 1) -> np.ndarray:
    """Every pixel takes the largest value of its (2r+1) x (2r+1) neighbourhood (a new array).

    On an owner image (cell index in the drawing order, -1 for none) each cell becomes a square of side 2r+1,
    and the cell drawn last still wins where squares overlap."""
    h, w = img.shape
    out = img.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            dst = out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
            src = img[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
            np.maximum(dst, src, out=dst)
    return out


def in_polygon(xs: np.ndarray, ys: np.ndarray, poly, grid: int = 256, exact_below: int = 50_000) -> np.ndarray:
    """Indices of the cells inside the polygon (even-odd rule); the bounding box is tested first.

    With many candidates, a grid over the bounding box decides most of them at once: a grid cell that no edge
    crosses is wholly inside or wholly outside, like its centre; only the points of the cells near an edge get
    the exact test. The result is the same as the exact test of every point."""
    poly = np.asarray(poly, np.float64)
    if len(poly) < 3:
        return np.empty(0, np.int64)
    (xmin, ymin), (xmax, ymax) = poly.min(0), poly.max(0)
    cand = np.flatnonzero((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax))
    x, y = xs[cand].astype(np.float64), ys[cand].astype(np.float64)
    if len(cand) < exact_below or xmax <= xmin or ymax <= ymin:
        return cand[_inside(x, y, poly)]
    gx, gy = (xmax - xmin) / grid, (ymax - ymin) / grid
    centres = (np.arange(grid) + 0.5)
    cx, cy = np.meshgrid(xmin + centres * gx, ymin + centres * gy)
    status = _inside(cx.ravel(), cy.ravel(), poly)
    near = np.zeros((grid, grid), np.int8)
    for (xi, yi), (xj, yj) in zip(poly, np.roll(poly, -1, 0)):
        steps = int(np.ceil(2 * max(abs(xj - xi) / gx, abs(yj - yi) / gy))) + 2   # at most half a cell apart
        t = np.linspace(0, 1, steps)
        ex = np.clip(((xi + t * (xj - xi)) - xmin) // gx, 0, grid - 1).astype(np.int64)
        ey = np.clip(((yi + t * (yj - yi)) - ymin) // gy, 0, grid - 1).astype(np.int64)
        near[ey, ex] = 1
    near = dilate(near, 1).ravel().astype(bool)      # and their neighbours: a point on a cell border is safe
    cell = (np.clip((y - ymin) // gy, 0, grid - 1).astype(np.int64) * grid
            + np.clip((x - xmin) // gx, 0, grid - 1).astype(np.int64))
    inside = status[cell]
    check = np.flatnonzero(near[cell])
    inside[check] = _inside(x[check], y[check], poly)
    return cand[inside]


def _inside(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Exact even-odd test of every point (float64)."""
    inside = np.zeros(len(x), bool)
    for (xi, yi), (xj, yj) in zip(poly, np.roll(poly, -1, 0)):
        if yi == yj:
            continue
        # (yi > y) != (yj > y): y in [min, max) of the edge; the crossing is computed for those points only
        band = np.flatnonzero((y >= min(yi, yj)) & (y < max(yi, yj)))
        hit = x[band] < (xj - xi) * (y[band] - yi) / (yj - yi) + xi
        inside[band[hit]] ^= True
    return inside


def span(v: np.ndarray, most: int = 200_000) -> tuple[float, float]:
    """0.1-99.9 % range of the finite values, from an even sample of at most `most` of them (the cells are in a
    random order, so a stride gives a random sample)."""
    step = max(1, len(v) // most)
    s = v[::step]
    s = s[np.isfinite(s)]
    if not len(s):
        return (0.0, 1.0)
    lo, hi = np.percentile(s, [0.1, 99.9])
    return (float(lo), float(hi)) if hi > lo else (float(lo) - 0.5, float(hi) + 0.5)


def limits(v: np.ndarray, margin: float = 0.05) -> tuple[float, float]:
    """Minimum and maximum of the finite values, widened by `margin` of their range on each side."""
    v = v[np.isfinite(v)]
    if not len(v):
        return (0.0, 1.0)
    lo, hi = v.min(), v.max()
    if hi <= lo:
        return (float(lo) - 0.5, float(hi) + 0.5)
    pad = (hi - lo) * margin
    return (float(lo - pad), float(hi + pad))

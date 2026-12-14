"""Contour lines of the density of a set of cells on two axes: the lines around the densest regions that hold 50,
80 and 95 % of the cells (highest density regions), from a smoothed grid of counts. No Qt here: the view draws
the lines.

The cells: the ones drawn in grey (not selected; all of them when nothing is selected), or a sample balanced
across the clusters (at most SAMPLE cells in all, each cluster giving as many as it can up to an equal share)."""
from __future__ import annotations

import numpy as np

from .raster import span

FRACTIONS = (0.5, 0.8, 0.95)
SAMPLE = 25_000                  # cells of the balanced sample, all clusters together
GRID = 200                       # squares on each side of the grid (short segments: smooth lines)
BLUR = 0.02                      # standard deviation of the Gaussian smoothing, as a fraction of the grid side
MIN_CELLS = 50                   # fewer cells: no contour


def share(counts: np.ndarray, total: int = SAMPLE) -> int:
    """The largest cap such that taking min(count, cap) cells of every cluster gives at most `total` cells (at
    least 1)."""
    counts = np.asarray(counts, np.int64)
    counts = counts[counts > 0]
    if not len(counts) or counts.sum() <= total:
        return int(counts.max(initial=1))
    lo, hi = 1, int(counts.max())
    while lo < hi:                                   # binary search on the cap
        mid = (lo + hi + 1) // 2
        if np.minimum(counts, mid).sum() <= total:
            lo = mid
        else:
            hi = mid - 1
    return lo


def balanced_sample(codes: np.ndarray, total: int = SAMPLE) -> np.ndarray:
    """Positions (in codes, which is in a random order) of a sample balanced across the codes: the first cells of
    each code, as many as an equal share allows; at most `total` in all."""
    if not len(codes):
        return np.empty(0, np.int64)
    cap = share(np.bincount(codes), total)
    idx = np.argsort(codes, kind="stable")
    sc = codes[idx]
    _, start, inverse = np.unique(sc, return_index=True, return_inverse=True)
    rank = np.arange(len(sc)) - start[inverse]
    return np.sort(idx[rank < cap])


def _smooth(z: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian smoothing (the edges are padded with zeros, which keeps the mass inside)."""
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    z = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, z)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, z)


def density_grid(x: np.ndarray, y: np.ndarray, n: int = GRID,
                 blur: float = BLUR) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Smoothed counts on an n x n grid (rows: y) over the 0.1-99.9 % range of the cells widened by 10 % on each
    side (a Gaussian blur of `blur` times the side), and that rectangle (x0, y0, x1, y1). None with fewer than
    MIN_CELLS cells with finite coordinates."""
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < MIN_CELLS:
        return None
    (x0, x1), (y0, y1) = span(x), span(y)
    px, py = (x1 - x0) * 0.1, (y1 - y0) * 0.1
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
    ix = np.floor((x - x0) / (x1 - x0) * n).astype(np.int64)
    iy = np.floor((y - y0) / (y1 - y0) * n).astype(np.int64)
    inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    z = np.bincount(iy[inside] * n + ix[inside], minlength=n * n).reshape(n, n).astype(np.float64)
    return _smooth(z, blur * n), (float(x0), float(y0), float(x1), float(y1))


def hdr_levels(z: np.ndarray, fractions=FRACTIONS) -> list[float]:
    """For each fraction p, the density level whose region (the squares at least that dense) holds p of the mass
    of the grid."""
    v = np.sort(z.ravel())[::-1]
    total = v.sum()
    if total <= 0:
        return []
    cum = np.cumsum(v) / total
    return [float(v[min(int(np.searchsorted(cum, p)), len(v) - 1)]) for p in fractions]

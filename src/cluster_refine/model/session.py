"""State of a session: the clustering in use, its statistics, the selection and the markers in use.

No Qt here: views subscribe with a callback that receives what changed ("clustering", "selection",
"markers", "spread")."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..io import Inputs
from .compare import DEFAULT_FLOOR, DEFAULT_SPREAD, SPREADS, Comparison, compare, iqr_marker, spread
from .stats import Stats, bin_markers

CLUSTERING, SELECTION, MARKERS, SPREAD = "clustering", "selection", "markers", "spread"
COMBINE = ("replace", "add", "remove", "intersect")       # how a gate changes the selection


class Session:
    def __init__(self, inputs: Inputs, seed: int = 0, spread: str = DEFAULT_SPREAD,
                 floor: float = DEFAULT_FLOOR):
        self.inputs = inputs
        self.bins = bin_markers(inputs.x, inputs.lo, inputs.hi)
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(inputs.n).astype(np.int32)   # drawing order shared by the 2D views
        self.markers_on = list(range(len(inputs.markers)))
        self.clusters: set[int] = set()
        self.cell_mask: np.ndarray | None = None    # cell mode: the selected cells; None in cluster mode
        self.combine = "replace"
        self.sel_version = 0                        # changes with the selection or the codes
        self.gate_epoch = 0                         # changes when the gates drawn so far no longer apply
        self._listeners: list[Callable[[str], None]] = []
        self._check_spread(spread, floor)
        self.spread_name, self.floor = spread, float(floor)
        self.all_median = None
        self.set_clustering(inputs.clusterings[0].name, notify=False)

    # ---- notifications
    def subscribe(self, fn: Callable[[str], None]) -> None:
        self._listeners.append(fn)

    def _notify(self, what: str) -> None:
        for fn in list(self._listeners):
            fn(what)

    # ---- clustering
    def set_clustering(self, name: str, notify: bool = True) -> None:
        c = self.inputs.clustering(name)
        self.clustering = c
        self.codes = c.codes.copy()                  # edits will change this copy only
        self.labels = dict(c.labels)
        self.ocodes = self.codes[self.order]
        self.stats = Stats(self.bins, self.codes, self.inputs.lo, self.inputs.hi)
        self.clusters = set()                       # a cell selection does not depend on the clustering
        self.sel_version += 1
        if self.all_median is None:                             # all the cells: the same for any clustering
            self.all_median = self.stats.overall([0.5])[0]
        self._update_stats()
        self._reference()
        if notify:
            self._notify(CLUSTERING)

    def _update_stats(self) -> None:
        """Statistics that follow the clustering (later: every edit)."""
        self.counts = self.stats.counts()
        q_lo, q_hi = SPREADS[self.spread_name]
        q = self.stats.quantiles([0.5, q_lo, q_hi])
        self.median = q[0]                                      # rows = codes, columns = markers
        self.spread_raw = q[2] - q[1]
        self.spread = spread(q[1], q[2], self.floor)
        self.present = np.flatnonzero(self.counts[1:] > 0) + 1  # codes with cells, unassigned excluded

    def _reference(self) -> None:
        """IQR_marker: from the clustering chosen, kept until another one is chosen or the spread changes."""
        self.iqr_marker, self.flagged = iqr_marker(self.spread_raw, self.present, self.floor)

    def label(self, code: int) -> str:
        return self.labels.get(int(code), "")

    # ---- spread setting
    @staticmethod
    def _check_spread(name: str, floor: float) -> None:
        if name not in SPREADS:
            raise ValueError(f"spread must be one of {', '.join(SPREADS)}")
        if not floor >= 0:
            raise ValueError("the floor of the spread must be 0 or more")

    def set_spread(self, name: str | None = None, floor: float | None = None) -> None:
        name = self.spread_name if name is None else name
        floor = self.floor if floor is None else float(floor)
        self._check_spread(name, floor)
        if (name, floor) == (self.spread_name, self.floor):
            return
        self.spread_name, self.floor = name, floor
        self._update_stats()
        self._reference()
        self._notify(SPREAD)

    # ---- comparison of the selected clusters
    def selected(self) -> np.ndarray:
        """Selected clusters that have cells, unassigned excluded, in code order."""
        return np.array([c for c in sorted(self.clusters)
                         if 0 < c < len(self.counts) and self.counts[c] > 0], np.int64)

    def comparison(self, markers=None) -> Comparison | None:
        rows = self.selected()
        cols = self.markers_on if markers is None else markers
        if not len(rows) or not len(cols):
            return None
        return compare(self.median, self.spread, self.iqr_marker, self.flagged, rows, cols, self.all_median)

    def cells_of(self, clusters) -> np.ndarray:
        """Cells of the clusters, in the drawing order."""
        return self.order[np.isin(self.ocodes, np.asarray(list(clusters), np.int64))]

    # ---- selection: clusters (cluster mode) or any cells (cell mode)
    @property
    def mode(self) -> str:
        return "clusters" if self.cell_mask is None else "cells"

    def select_clusters(self, clusters, add: bool = False) -> None:
        """Cluster mode. add: toggle these clusters in the current cluster selection."""
        clusters = {int(c) for c in clusters}
        if self.cell_mask is not None:
            add = False
        self.clusters = (self.clusters ^ clusters) if add else clusters
        self.cell_mask = None
        self._selection_changed(gates_end=True)

    def clear_selection(self) -> None:
        self.clusters = set()
        self.cell_mask = None
        self._selection_changed(gates_end=True)

    def set_combine(self, how: str) -> None:
        if how not in COMBINE:
            raise ValueError(f"combine must be one of {', '.join(COMBINE)}")
        self.combine = how

    def select_cells(self, cells, how: str | None = None) -> None:
        """Cell mode: combine these cells (indices) with the current selection, whatever its mode (the cells of
        the selected clusters count). how: replace, add, remove or intersect; default self.combine."""
        how = self.combine if how is None else how
        if how not in COMBINE:
            raise ValueError(f"combine must be one of {', '.join(COMBINE)}")
        new = np.zeros(self.inputs.n, bool)
        new[np.asarray(cells, np.int64)] = True
        cur = self.selection_mask()
        if how == "replace" or cur is None:
            mask = new if how in ("replace", "add") else np.zeros_like(new)
        elif how == "add":
            mask = cur | new
        elif how == "remove":
            mask = cur & ~new
        else:
            mask = cur & new
        self.clusters = set()
        self.cell_mask = mask
        self._selection_changed(gates_end=how == "replace")

    def _selection_changed(self, gates_end: bool) -> None:
        self.sel_version += 1
        if gates_end:
            self.gate_epoch += 1
        self._notify(SELECTION)

    def selection_mask(self) -> np.ndarray | None:
        """Selected cells (bool per cell), None when nothing is selected."""
        if self.cell_mask is not None:
            return self.cell_mask
        if self.clusters:
            return np.isin(self.codes, np.asarray(sorted(self.clusters), np.int64))
        return None

    def selected_counts(self) -> np.ndarray:
        """Selected cells of every code (index = code)."""
        m = self.selection_mask()
        if m is None:
            return np.zeros(len(self.counts), np.int64)
        return np.bincount(self.codes[m], minlength=len(self.counts))[:len(self.counts)]

    # ---- markers shared by the views
    def set_markers(self, idx) -> None:
        idx = sorted({int(i) for i in idx})
        if any(i < 0 or i >= len(self.inputs.markers) for i in idx):
            raise IndexError("marker index out of range")
        self.markers_on = idx
        self._notify(MARKERS)

    # ---- result
    def result(self) -> dict:
        """Arguments of io.write_result for an applied session."""
        return {"codes": self.codes, "source": self.clustering.name,
                "labels": {c: self.labels[c] for c in self.present if c in self.labels},
                "history": [], "settings": {"markers": [self.inputs.names[i] for i in self.markers_on],
                                            "spread": self.spread_name, "spread_floor": self.floor}}

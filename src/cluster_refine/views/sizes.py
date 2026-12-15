"""Number of cells of every cluster, in the order of the heatmap, on a square root (default), log10 or linear
scale (menu "..."); the ticks give numbers of cells whatever the scale. In cell mode, the part of each bar in
colour is the fraction of the cluster that is selected (that fraction of the height of the bar)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QHBoxLayout, QMenu, QToolButton, QVBoxLayout, QWidget

from ..model.session import Session
from .common import DIM, Hub, ctrl, plot_widget, tick_step

SCALES = ("sqrt", "log10", "linear")
DEFAULT_SCALE = "sqrt"
SCALE_TEXT = {"sqrt": "Square root", "log10": "Log10", "linear": "Linear"}
AXIS_TEXT = {"sqrt": "cells (square root scale)", "log10": "cells (log10 scale)", "linear": "cells"}
TICKS = 6                                    # about this many ticks on the vertical axis


def scaled(counts: np.ndarray, scale: str) -> np.ndarray:
    """Height of the bars: the counts on a scale (log10 of at least 1 cell)."""
    c = np.asarray(counts, np.float64)
    if scale == "sqrt":
        return np.sqrt(np.maximum(c, 0))
    if scale == "log10":
        return np.log10(np.maximum(c, 1))
    return c


def count_text(v: float) -> str:
    """A number of cells, short: 950, 1,500, 20k, 1.5M."""
    v = float(v)
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e4:
        return f"{v / 1e3:g}k"
    return f"{v:,.0f}"


def count_ticks(top: float, scale: str) -> list[tuple[float, str]]:
    """Ticks of the vertical axis up to `top` cells: (position on the scale, number of cells). Log10: the powers
    of 10. Otherwise round numbers (1, 2, 5 x 10^k) at least 1/TICKS of the height apart, 0 included."""
    top = max(float(top), 1.0)
    if scale == "log10":
        return [(float(k), count_text(10 ** k)) for k in range(int(np.floor(np.log10(top))) + 1)]
    candidates = sorted({m * 10 ** k for k in range(int(np.log10(top)) + 2) for m in (1, 2, 5)
                         if m * 10 ** k <= top})
    height = float(scaled(np.array([top]), scale)[0])
    gap = height / TICKS
    chosen, last = [], None
    for v in reversed(candidates):                # from the top, so the largest round number is shown
        y = float(scaled(np.array([v]), scale)[0])
        if y >= gap and (last is None or last - y >= gap):     # never too close to 0, always shown
            chosen.append((y, count_text(v)))
            last = y
    return [(0.0, "0")] + sorted(chosen)


class Sizes(QWidget):
    def __init__(self, session: Session, hub: Hub, lut: np.ndarray):
        super().__init__()
        self.s, self.lut = session, lut
        self.scale = DEFAULT_SCALE
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        bar = QHBoxLayout()
        bar.addStretch(1)
        self.menu = QMenu(self)
        group = QActionGroup(self)
        self.scale_actions = {}
        for name in SCALES:
            a = QAction(f"{SCALE_TEXT[name]} scale", self, checkable=True)
            a.setChecked(name == self.scale)
            group.addAction(a)
            self.menu.addAction(a)
            a.toggled.connect(lambda on, name=name: on and self.set_scale(name))
            self.scale_actions[name] = a
        button = QToolButton()
        button.setText("...")
        button.setToolTip("Options of this view: the scale of the bars")
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setMenu(self.menu)
        bar.addWidget(button)
        lay.addLayout(bar)
        self.pw = plot_widget()
        self.pw.setLabel("bottom", "cluster")
        self.pw.setToolTip("Click a bar: select the cluster (Ctrl: add or remove). With cells selected, the "
                           "coloured part of a bar is the fraction of the cluster selected")
        self.vb = self.pw.getViewBox()
        self.vb.setMouseEnabled(False, False)
        self.bars = self.part = None
        self.fraction = None
        self.heights = np.empty(0)
        lay.addWidget(self.pw)
        self.timer = QTimer(self, singleShot=True, interval=0)
        self.timer.timeout.connect(self.refresh)
        hub.changed.connect(lambda what: self.timer.start())
        self.pw.scene().sigMouseClicked.connect(self.clicked)
        self.vb.sigResized.connect(lambda *a: self.ticks())
        self.refresh()

    def set_scale(self, scale: str) -> None:
        if scale not in SCALES:
            raise ValueError(f"unknown scale: {scale}")
        self.scale = scale
        if not self.scale_actions[scale].isChecked():
            self.scale_actions[scale].setChecked(True)
        self.refresh()

    def refresh(self) -> None:
        s = self.s
        rows = s.rows()
        for item in (self.bars, self.part):
            if item is not None:
                self.pw.removeItem(item)
        self.part = None
        x = np.arange(len(rows))
        height = self.heights = scaled(s.counts[rows], self.scale)
        colours = self.lut[rows].copy()
        if s.mode == "cells":
            # the whole bar in grey, the selected fraction of the cluster filled with its colour
            self.fraction = s.selected_counts()[rows] / np.maximum(s.counts[rows], 1)
            self.bars = pg.BarGraphItem(x=x, height=height, width=0.8, brush=pg.mkBrush(*DIM), pen=None)
            keep = self.fraction > 0
            self.part = pg.BarGraphItem(x=x[keep], height=height[keep] * self.fraction[keep], width=0.8,
                                        brushes=[pg.mkBrush(*c) for c in colours[keep]], pen=None)
        else:
            self.fraction = None
            if s.clusters:
                colours[~np.isin(rows, list(s.clusters))] = DIM
            self.bars = pg.BarGraphItem(x=x, height=height, width=0.8,
                                        brushes=[pg.mkBrush(*c) for c in colours], pen=None)
        self.pw.addItem(self.bars)
        if self.part is not None:
            self.pw.addItem(self.part)
        top = max(float(s.counts.max(initial=0)), 10.0)
        self.pw.setLabel("left", AXIS_TEXT[self.scale])
        self.pw.getAxis("left").setTicks([count_ticks(top, self.scale)])
        self.ticks()
        y_top = float(scaled(np.array([top]), self.scale)[0]) * 1.05
        self.vb.setRange(xRange=(-0.6, len(rows) - 0.4), yRange=(0, y_top), padding=0)

    def ticks(self) -> None:
        rows = self.s.rows()
        step = tick_step(len(rows), self.vb.width(), 24)
        self.pw.getAxis("bottom").setTicks([[(i, str(c)) for i, c in enumerate(rows)][::step]])

    def clicked(self, ev) -> None:
        pos = ev.scenePos()
        if ev.button() != Qt.MouseButton.LeftButton or not self.vb.sceneBoundingRect().contains(pos):
            return
        i = int(round(self.vb.mapSceneToView(pos).x()))
        rows = self.s.rows()
        if 0 <= i < len(rows):
            self.s.select_clusters([rows[i]], add=ctrl(ev))

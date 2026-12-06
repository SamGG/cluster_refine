"""Control panel: clustering, selection, markers in use, Apply / Cancel, and where the panel is docked."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMenu, QPushButton, QToolButton, QVBoxLayout, QWidget)

from ..model.compare import SPREADS
from ..model.session import CLUSTERING, MARKERS, SELECTION, Session
from .common import Hub

LEFT, RIGHT = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea


class ControlPanel(QWidget):
    dock_side = Signal(Qt.DockWidgetArea)
    apply = Signal()
    cancel = Signal()

    def __init__(self, session: Session, hub: Hub):
        super().__init__()
        self.s = session
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        self.mode = QLabel()
        top.addWidget(self.mode, 1)
        self.position = QToolButton()
        self.position.setText("Panel")
        self.position.setToolTip("Where this panel is docked")
        self.position.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.position)
        self.dock_left = menu.addAction("Dock on the left", lambda: self.dock_side.emit(LEFT))
        self.dock_right = menu.addAction("Dock on the right", lambda: self.dock_side.emit(RIGHT))
        self.position.setMenu(menu)
        top.addWidget(self.position)
        lay.addLayout(top)

        box = QGroupBox("Clustering")
        bl = QVBoxLayout(box)
        self.clustering = QComboBox()
        self.clustering.addItems([c.name for c in session.inputs.clusterings])
        self.clustering.currentTextChanged.connect(self._clustering_chosen)
        bl.addWidget(self.clustering)
        lay.addWidget(box)

        box = QGroupBox("Spread")
        box.setToolTip("Spread of a cluster on a marker, used by the comparison and the PCA. It is raised to the "
                       "floor at least; IQR_marker is the median of the spreads of the clusters")
        bl = QHBoxLayout(box)
        self.spread = QComboBox()
        self.spread.addItems(list(SPREADS))
        self.spread.setCurrentText(session.spread_name)
        self.spread.setToolTip("Quantiles whose distance is the spread")
        bl.addWidget(self.spread)
        bl.addWidget(QLabel("floor"))
        self.floor = QDoubleSpinBox()
        self.floor.setRange(0, 10)
        self.floor.setSingleStep(0.1)
        self.floor.setDecimals(2)
        self.floor.setValue(session.floor)
        self.floor.setToolTip("Smallest spread, on the transformed scale")
        bl.addWidget(self.floor)
        self.spread_timer = QTimer(self, singleShot=True, interval=300)
        self.spread_timer.timeout.connect(self._spread_chosen)
        self.spread.currentTextChanged.connect(lambda *a: self.spread_timer.start())
        self.floor.valueChanged.connect(lambda *a: self.spread_timer.start())
        lay.addWidget(box)

        box = QGroupBox("Selection")
        bl = QVBoxLayout(box)
        self.selection = QLabel()
        self.selection.setWordWrap(True)
        bl.addWidget(self.selection)
        row = QHBoxLayout()
        row.addWidget(QLabel("Gate:"))
        self.combine = QComboBox()
        for how, text in (("replace", "replace"), ("add", "add"), ("remove", "remove"),
                          ("intersect", "intersect")):
            self.combine.addItem(text, how)
        self.combine.setToolTip("How a new gate changes the selection: replace it, add its cells, remove its "
                                "cells, or keep only the cells in both (the cells of selected clusters count)")
        self.combine.currentIndexChanged.connect(lambda *a: session.set_combine(self.combine.currentData()))
        row.addWidget(self.combine, 1)
        bl.addLayout(row)
        clear = QPushButton("Clear selection")
        clear.clicked.connect(session.clear_selection)
        bl.addWidget(clear)
        lay.addWidget(box)

        box = QGroupBox("Markers")
        box.setToolTip("Markers of the heatmaps, the comparison and the PCA (unless it has its own)")
        bl = QVBoxLayout(box)
        self.markers = QListWidget()
        for name in session.inputs.names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.markers.addItem(item)
        self.markers_timer = QTimer(self, singleShot=True, interval=150)
        self.markers_timer.timeout.connect(self._markers_chosen)
        self.markers.itemChanged.connect(lambda item: self.markers_timer.start())
        bl.addWidget(self.markers, 1)
        row = QHBoxLayout()
        for text, state in (("All", Qt.CheckState.Checked), ("None", Qt.CheckState.Unchecked)):
            b = QPushButton(text)
            b.clicked.connect(lambda checked=False, st=state: self.check_all(st))
            row.addWidget(b)
        bl.addLayout(row)
        lay.addWidget(box, 1)

        row = QHBoxLayout()
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Keep this clustering and close")
        self.apply_button.clicked.connect(self.apply)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Close without keeping anything")
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.apply_button)
        row.addWidget(self.cancel_button)
        lay.addLayout(row)

        hub.changed.connect(self.on_change)
        self.on_change(SELECTION)

    def check_all(self, state: Qt.CheckState) -> None:
        for i in range(self.markers.count()):
            self.markers.item(i).setCheckState(state)

    def _markers_chosen(self) -> None:
        on = [i for i in range(self.markers.count())
              if self.markers.item(i).checkState() == Qt.CheckState.Checked]
        if on != self.s.markers_on:
            self.s.set_markers(on)

    def _spread_chosen(self) -> None:
        self.s.set_spread(self.spread.currentText(), round(self.floor.value(), 2))

    def _clustering_chosen(self, name: str) -> None:
        if name and name != self.s.clustering.name:
            self.s.set_clustering(name)

    def on_change(self, what: str) -> None:
        if what in (SELECTION, CLUSTERING):
            s = self.s
            self.mode.setText(f"<b>Mode: {s.mode}</b>")
            if s.mode == "cells":
                n = int(s.cell_mask.sum())
                touched = int((s.selected_counts()[1:] > 0).sum())
                self.selection.setText(f"{n:,} cells ({100 * n / max(s.inputs.n, 1):.1f}%), "
                                       f"in {touched} clusters")
            elif s.clusters:
                n = int(s.counts[[c for c in s.clusters if c < len(s.counts)]].sum())
                names = ", ".join(str(c) for c in sorted(s.clusters))
                self.selection.setText(f"{len(s.clusters)} clusters ({n:,} cells): {names}")
            else:
                self.selection.setText("No cluster selected")
        if what == CLUSTERING and self.clustering.currentText() != self.s.clustering.name:
            self.clustering.setCurrentText(self.s.clustering.name)
        if what == MARKERS:
            self.markers.blockSignals(True)
            for i in range(self.markers.count()):
                self.markers.item(i).setCheckState(
                    Qt.CheckState.Checked if i in self.s.markers_on else Qt.CheckState.Unchecked)
            self.markers.blockSignals(False)

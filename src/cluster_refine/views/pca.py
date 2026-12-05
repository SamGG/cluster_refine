"""PCA of the cells of the selected clusters (all the clusters when none is selected).

Following (default): refitted when the selection, the clustering, the spread or the markers change. Stopped: the
axes stay, and the cells of the clusters selected since then are projected on them. The PCA uses the markers of
the other views, or its own subset."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem,
                               QSizePolicy, QToolButton, QVBoxLayout)

from ..model.pca import balanced, cap_for, fit, project
from ..model.session import CLUSTERING, MARKERS, SELECTION, SPREAD, Session
from .common import Hub
from .plot2d import CellPlot


class PcaView(CellPlot):
    TIP = CellPlot.TIP + " Axes fitted on a balanced sample, each marker divided by its IQR_marker."

    def __init__(self, session: Session, hub: Hub, lut: np.ndarray):
        super().__init__(session, hub, lut)
        self.fitted = None                    # model.pca.Fit
        self.own_markers: list[int] | None = None
        self.follow = QToolButton()
        self.follow.setCheckable(True)
        self.follow.setChecked(True)
        self.follow.setToolTip("Following: the axes are fitted again when the selection changes. "
                               "Stopped: the axes stay")
        self.follow.toggled.connect(self._follow_toggled)
        self.bar.addWidget(self.follow)
        self.markers_button = QToolButton()
        self.markers_button.setText("Markers...")
        self.markers_button.setToolTip("Markers of the PCA: those of the other views, or a subset")
        self.markers_button.clicked.connect(self.choose_markers)
        self.bar.addWidget(self.markers_button)
        self.state = QLabel()
        self.state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)   # never widens the dock
        self.bar.addWidget(self.state, 1)
        self.timer = QTimer(self, singleShot=True, interval=0)
        self.timer.timeout.connect(self.update_pca)
        hub.changed.connect(self.on_change)
        self._follow_toggled(True)

    @property
    def following(self) -> bool:
        return self.follow.isChecked()

    def markers(self) -> list[int]:
        return self.s.markers_on if self.own_markers is None else self.own_markers

    def set_markers(self, markers: list[int] | None) -> None:
        """None: the markers of the other views."""
        self.own_markers = None if markers is None else sorted({int(i) for i in markers})
        self.update_pca(refit=True)

    def _follow_toggled(self, on: bool) -> None:
        self.follow.setText("Following" if on else "Stopped")
        if on:
            self.update_pca(refit=True)
        else:
            self._show_state()

    def on_change(self, what: str) -> None:
        if what in (SELECTION, CLUSTERING, SPREAD) or (what == MARKERS and self.own_markers is None):
            self.timer.start()

    def update_pca(self, refit: bool | None = None) -> None:
        s = self.s
        clusters = s.selected()
        if not len(clusters):
            clusters = s.present
        self.clusters = clusters
        cells = s.cells_of(clusters)
        refit = (self.following or self.fitted is None) if refit is None else refit
        if refit:
            sample = cells[balanced(s.codes[cells], cap_for(len(clusters)))]
            new = fit(s.inputs.x, sample, self.markers(), s.iqr_marker, self.fitted)
            if new is not None or self.fitted is None or self.following:
                self.fitted = new
        if self.fitted is None:
            self.set_points(np.empty(0, np.int32), np.empty(0, np.float32), np.empty(0, np.float32), whole=False)
            self._show_state()
            return
        px, py = project(s.inputs.x, cells, self.fitted)
        v = self.fitted.variance * 100
        self.pw.setLabel("bottom", f"PC1 ({v[0]:.0f}%)")
        self.pw.setLabel("left", f"PC2 ({v[1]:.0f}%)")
        self.set_points(cells, px, py, whole=bool(refit))
        self._show_state()

    def _show_state(self) -> None:
        if self.fitted is None:
            self.state.setText("no marker" if not self.markers() else "too few cells")
            return
        which = "selected" if len(self.s.selected()) else "all"
        own = "" if self.own_markers is None else f", {len(self.fitted.markers)} own markers"
        self.state.setText(f"{which} clusters ({len(self.cells):,} cells), fit on "
                           f"{self.fitted.cells:,}{own}")

    def choose_markers(self) -> None:
        d = MarkerDialog(self.s.inputs.names, self.own_markers, self.s.markers_on, self)
        if d.exec() == QDialog.DialogCode.Accepted:
            self.set_markers(d.chosen())


class MarkerDialog(QDialog):
    def __init__(self, names: list[str], own: list[int] | None, shared: list[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Markers of the PCA")
        lay = QVBoxLayout(self)
        self.same = QCheckBox("The markers of the other views")
        self.same.setChecked(own is None)
        lay.addWidget(self.same)
        self.list = QListWidget()
        on = set(shared if own is None else own)
        for i, name in enumerate(names):
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if i in on else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.setEnabled(own is not None)
        self.same.toggled.connect(lambda checked: self.list.setEnabled(not checked))
        lay.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def chosen(self) -> list[int] | None:
        if self.same.isChecked():
            return None
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.CheckState.Checked]

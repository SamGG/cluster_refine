import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QDockWidget

from cluster_refine import browse, read_inputs, read_result
from cluster_refine.__main__ import main
from cluster_refine.model.session import Session
from cluster_refine.views.common import DIM
from cluster_refine.views.window import RefineWindow


@pytest.fixture
def window(qapp, inputs_dir, tmp_path):
    w = RefineWindow(Session(read_inputs(inputs_dir)), tmp_path / "result.json")
    w.resize(1400, 900)
    w.show()
    for _ in range(3):
        qapp.processEvents()
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


def settle(qapp):
    for _ in range(3):
        qapp.processEvents()


def test_grid_of_views_and_controls(window):
    titles = [[d.windowTitle() for d in row] for row in window.grid]
    assert titles == [
        ["Minimum spanning tree", "Median heatmap", "2D plot 1", "2D plot 2"],
        ["Parallel coordinates", "Comparison of the selected clusters", "2D plot 3", "2D plot 4"],
        ["Cluster sizes", "Confusion matrix", "PCA", "2D plot 5"]]
    assert len(window.findChildren(QDockWidget)) == 13
    assert window.dockWidgetArea(window.control_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert window.plots[1].cx.currentText() == "umap 1" and window.plots[2].cc.currentText() == "density"


def test_columns_of_views_are_even(window, qapp):
    # offscreen glyphs are about 10 px wide, wider than real fonts: give each column 335 px
    window.resize(1600, 900)
    settle(qapp)
    window.even_grid()
    settle(qapp)
    widths = [d.width() for d in window.grid[0]]
    assert max(widths) < 1.15 * min(widths), widths     # no view forces its column wider


def test_controls_dock_on_either_side(window, qapp):
    window.control.dock_right.trigger()
    settle(qapp)
    assert window.dockWidgetArea(window.control_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    panel = window.control_dock.geometry()
    top, bottom = window.grid[0][0].geometry().top(), window.grid[2][0].geometry().bottom()
    assert panel.left() > max(d.geometry().right() for row in window.grid for d in row)   # a column, at the right
    assert panel.height() >= 0.95 * (bottom - top)                                       # of full height
    window.control_dock.setFloating(True)
    window.control.dock_left.trigger()
    settle(qapp)
    assert not window.control_dock.isFloating()
    assert window.dockWidgetArea(window.control_dock) == Qt.DockWidgetArea.LeftDockWidgetArea


def test_selection_is_shared_by_the_views(window, qapp):
    s = window.s
    window.heatmap.select_row(0)
    settle(qapp)
    first = int(s.present[0])
    assert s.clusters == {first} and "1 clusters" in window.control.selection.text()
    plot = window.plots[1]
    rgba = plot.img.image.reshape(-1, 4)
    drawn = plot.owner >= 0
    codes = s.ocodes[plot.owner[drawn]]
    assert (rgba[drawn][codes != first] == DIM).all()
    assert (rgba[drawn][codes == first] != DIM).any(axis=1).all()
    # a click in a 2D plot selects the cluster of the cell drawn there
    x0, x1, y0, y1, w, h = plot.key
    pixel = int(np.flatnonzero(drawn)[0])
    cell_code = int(s.ocodes[plot.owner[pixel]])
    x = x0 + (pixel % w + 0.5) * (x1 - x0) / w
    y = y0 + (pixel // w + 0.5) * (y1 - y0) / h
    assert plot.cluster_at(x, y) == cell_code


def test_markers_and_clustering_from_the_controls(window, qapp):
    c = window.control
    c.check_all(Qt.CheckState.Unchecked)
    c.markers.item(2).setCheckState(Qt.CheckState.Checked)
    c._markers_chosen()
    settle(qapp)
    assert window.s.markers_on == [2]
    assert window.heatmap.img.image.shape[1] == 1
    c.clustering.setCurrentText("computed")
    settle(qapp)
    assert window.s.clustering.name == "computed"
    assert window.heatmap.img.image.shape[0] == len(window.s.present)


def test_comparison_of_the_selected_clusters(window, qapp):
    view, s = window.compare, window.s
    assert view.c is None and view.empty.isVisible()
    s.select_clusters([2, 5, 7])
    settle(qapp)
    c = view.c
    assert c.clusters.tolist() == [2, 5, 7] and view.mode() == "scaled"
    assert view.img.image.shape == (3, len(s.markers_on))
    np.testing.assert_allclose(view.values, c.scaled)
    assert "mean of the clusters" in view.legend.text()
    view.sort.setChecked(True)
    settle(qapp)
    first = np.nanmax(np.abs(c.scaled), axis=0).argmax()
    assert view.cols[0] == c.markers[first]
    view.display.setCurrentIndex(view.display.findData("median"))
    settle(qapp)
    assert view.rows[0] == "reference" and view.img.image.shape[0] == 4
    assert "median" in view.describe(1, 0) and view.describe(0, 0).startswith("reference")
    view.display.setCurrentIndex(view.display.findData("ratio"))
    settle(qapp)
    assert "white 1" in view.legend.text()
    s.select_clusters([4])
    settle(qapp)
    assert view.rows == [view.rows[0]] and "all cells" in view.legend.text()


def test_pca_follows_the_selection_or_stops(window, qapp):
    pca, s = window.pca, window.s
    settle(qapp)
    assert len(pca.cells) == int((s.codes > 0).sum()) and pca.fitted is not None   # all clusters
    assert pca.follow.text() == "Following" and "all clusters" in pca.state.text()
    s.select_clusters([1, 3])
    settle(qapp)
    assert set(np.unique(s.codes[pca.cells]).tolist()) == {1, 3} and "selected" in pca.state.text()
    axes = pca.fitted.axes.copy()
    pca.follow.setChecked(False)
    s.select_clusters([2, 6])
    settle(qapp)
    assert pca.follow.text() == "Stopped" and set(np.unique(s.codes[pca.cells]).tolist()) == {2, 6}
    np.testing.assert_array_equal(pca.fitted.axes, axes)         # stopped: same axes, new cells
    pca.follow.setChecked(True)
    settle(qapp)
    assert not np.array_equal(pca.fitted.axes, axes)
    pca.set_markers([0, 1])
    settle(qapp)
    assert pca.fitted.markers.tolist() == [0, 1] and "2 own markers" in pca.state.text()
    window.control.check_all(Qt.CheckState.Unchecked)
    window.control._markers_chosen()
    settle(qapp)
    assert pca.fitted.markers.tolist() == [0, 1]                 # its own markers do not follow
    pca.set_markers(None)
    settle(qapp)
    assert pca.fitted is None and pca.state.text() == "no marker" and len(pca.cells) == 0


def test_spread_from_the_controls(window, qapp):
    c = window.control
    c.spread.setCurrentText("q10-q90")
    c.floor.setValue(1.5)
    c._spread_chosen()
    settle(qapp)
    assert window.s.spread_name == "q10-q90" and window.s.floor == 1.5
    assert (window.s.iqr_marker >= 1.5).all()


def test_apply_writes_the_result(window, tmp_path):
    window.s.select_clusters([1])
    window.control.apply_button.click()
    doc = read_result(tmp_path / "result.json")
    assert doc["status"] == "applied" and doc["source"] == "reference"
    np.testing.assert_array_equal(doc["codes"], window.s.codes)
    assert not window.isVisible()


def test_closing_the_window_cancels(window, tmp_path):
    results = []
    window.finished.connect(results.append)
    window.close()
    window.close()
    assert results == [{"status": "cancelled"}]
    assert read_result(tmp_path / "result.json")["status"] == "cancelled"


def test_browse_returns_the_decision(qapp, inputs_dir, tmp_path):
    def apply():
        for w in QApplication.topLevelWidgets():
            if isinstance(w, RefineWindow) and w.result is None and w.isVisible():
                w.finish("applied")
                return
        QTimer.singleShot(50, apply)
    QTimer.singleShot(50, apply)
    out = browse(inputs_dir, tmp_path / "r.json")
    assert out["status"] == "applied" and read_result(tmp_path / "r.json")["status"] == "applied"


def test_command_line(tmp_path, capsys):
    assert main([str(tmp_path / "nothing")]) == 1
    assert "No meta.json" in capsys.readouterr().err
    out = subprocess.run([sys.executable, "-m", "cluster_refine", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "cluster_refine 0.1.0" in out.stdout

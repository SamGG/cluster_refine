import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer
from PySide6.QtWidgets import QApplication, QDockWidget

from cluster_refine import __version__, browse, read_inputs, read_result
from cluster_refine.__main__ import main
from cluster_refine.model.pca import Fit, top_markers
from cluster_refine.model.session import Session
from cluster_refine.views.common import DIM
from cluster_refine.views.pca import vectors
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


def settle(qapp, ms: int = 60):
    """Run the event loop a little: the views redraw on timers (the PCA after 30 ms)."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    for _ in range(3):
        qapp.processEvents()


def test_grid_of_views_and_controls(window):
    titles = [[d.windowTitle() for d in row] for row in window.grid]
    assert titles == [
        ["Minimum spanning tree", "Median heatmap", "2D plot 1", "2D plot 2"],
        ["Parallel coordinates", "Comparison of the selected clusters", "2D plot 3", "2D plot 4"],
        ["Cluster sizes", "Confusion matrix", "PCA", "2D plot 5"]]
    assert len(window.findChildren(QDockWidget)) == 13
    assert window.dockWidgetArea(window.control_dock) == Qt.DockWidgetArea.RightDockWidgetArea   # at start
    assert window.plots[0].cx.currentText() == "umap 1" and window.plots[2].colour() == "density"
    assert window.plots[1].cx.currentText() == window.s.inputs.names[0]                     # no other embedding


def test_columns_of_views_are_even(window, qapp):
    # offscreen glyphs are about 10 px wide, wider than real fonts: give each column 335 px
    window.resize(1600, 900)
    settle(qapp)
    window.even_grid()
    settle(qapp)
    widths = [d.width() for d in window.grid[0]]
    assert max(widths) < 1.15 * min(widths), widths     # no view forces its column wider


def test_controls_dock_on_either_side(window, qapp):
    settle(qapp)                                         # on the right at start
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
    panel = window.control_dock.geometry()
    assert panel.right() < min(d.geometry().left() for row in window.grid for d in row)
    window.control.dock_right.trigger()
    settle(qapp)
    assert window.dockWidgetArea(window.control_dock) == Qt.DockWidgetArea.RightDockWidgetArea


def test_selection_is_shared_by_the_views(window, qapp):
    s = window.s
    window.heatmap.select_row(0)
    settle(qapp)
    first = int(s.rows()[0])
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


def test_enlarged_dots(window, qapp):
    plot = window.plots[0]
    settle(qapp)
    assert plot.enlarge.text() == "Enlarge dots" and plot.enlarge.isChecked()          # on at the start
    plot.enlarge.setChecked(False)
    settle(qapp)
    small = int((plot.shown >= 0).sum())
    plot.enlarge.setChecked(True)
    settle(qapp)
    assert (plot.shown >= 0).sum() > 2 * small
    x0, x1, y0, y1, w, h = plot.key
    owner = plot.owner.reshape(h, w)
    iy, ix = np.argwhere(owner >= 0)[0]
    for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1)):           # a pixel next to a dot belongs to a dot
        y, x = iy + dy, ix + dx
        if 0 <= y < h and 0 <= x < w:
            c = plot.cluster_at(x0 + (x + 0.5) * (x1 - x0) / w, y0 + (y + 0.5) * (y1 - y0) / h)
            assert c is not None
    window.pca.enlarge.setChecked(True)                           # the PCA has the same menu
    settle(qapp)
    assert window.pca.menu.actions()[0] is window.pca.enlarge


def test_pca_marker_vectors(window, qapp):
    pca = window.pca
    settle(qapp)
    names = [n for n, x, y in pca.vectors]
    assert 2 <= len(names) <= 4 and len(pca.vector_items) == 3 * len(names)
    top = [window.s.inputs.names[j] for j in top_markers(pca.fitted)]
    assert len(names) == len(top) and sorted(m for n in names if n for m in n.split(", ")) == sorted(top)   # every marker labelled once
    longest = max(np.hypot(x, y) for n, x, y in pca.vectors)
    (x0, x1), (y0, y1) = pca.vb.viewRange()
    assert longest < max(x1 - x0, y1 - y0)
    # the arrow head points away from the centre on the screen
    name, x, y = pca.vectors[0]
    head = pca.vector_items[1]
    origin, tip = pca.vb.mapViewToScene(QPointF(0, 0)), pca.vb.mapViewToScene(QPointF(x, y))
    angle = np.degrees(np.arctan2(-(tip.y() - origin.y()), -(tip.x() - origin.x())))
    assert abs(head.opts["angle"] - angle) < 1e-6
    pca.show_vectors.setChecked(False)
    assert pca.vector_items == []
    pca.show_vectors.setChecked(True)
    assert len(pca.vector_items) == 3 * len(names)


def test_vectors_with_the_same_tip_share_a_label():
    f = Fit(markers=np.array([0, 1, 2]), center=np.zeros(3), scale=np.ones(3),
            axes=np.array([[0.8, 0.0], [0.0, 0.7], [0.02, 0.69]]), variance=np.array([0.5, 0.3]), cells=10)
    px = np.linspace(-5, 5, 100).astype(np.float32)          # extent about 10 on both axes
    got = vectors(f, px, px, ["A", "B", "C"])
    assert [g[0] for g in got] == ["A", "C, B", ""]          # axis 1: A, C (0.02); axis 2: B
    assert np.hypot(got[0][1], got[0][2]) == pytest.approx(0.4 * np.ptp(np.percentile(px, [0.1, 99.9])))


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


def test_apply_returns_colours_and_tree(window, tmp_path, qapp):
    settle(qapp)
    s = window.s
    window.control.apply_button.click()
    doc = read_result(tmp_path / "result.json")
    codes = [int(c) for c in s.present]
    assert sorted(doc["colours"]) == [0] + codes and doc["colours"][0] == "#969696"
    assert all(len(v) == 7 and v.startswith("#") for v in doc["colours"].values())
    tree = doc["tree"]
    assert [n["code"] for n in tree["nodes"]] == codes
    assert [n["n_cells"] for n in tree["nodes"]] == [int(s.counts[c]) for c in codes]
    assert all(n["colour"] == doc["colours"][n["code"]] for n in tree["nodes"])
    assert len(tree["edges"]) == len(codes) - 1 and all(e["length"] > 0 for e in tree["edges"])
    assert tree["markers"] == [s.inputs.names[j] for j in s.markers_on]
    # the layout continues the one shown by the view
    pos = window.tree.pos
    if pos:
        xy = np.array([[n["x"], n["y"]] for n in tree["nodes"]])
        shown = np.array([pos[c] for c in codes])
        assert np.abs(xy - shown).max() < 0.5 * np.ptp(shown)


def test_tree_without_marker_in_use(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    s.markers_on = []
    tree = s.tree()
    assert tree["edges"] == [] and tree["markers"] == []
    assert all(n["x"] is None and n["y"] is None for n in tree["nodes"])
    s.markers_on = [0, 1, 2]
    tree = s.tree()
    assert len(tree["edges"]) == len(tree["nodes"]) - 1
    assert {e["from"] for e in tree["edges"]} | {e["to"] for e in tree["edges"]} == {n["code"] for n in tree["nodes"]}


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
    assert out.returncode == 0 and f"cluster_refine {__version__}" in out.stdout

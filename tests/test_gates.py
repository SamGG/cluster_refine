import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer

from cluster_refine import read_inputs
from cluster_refine.model.raster import raster
from cluster_refine.model.session import SELECTION, Session
from cluster_refine.views.common import DIM
from cluster_refine.views.window import RefineWindow


def settle(qapp, ms: int = 60):
    """Run the event loop a little: the views redraw on timers (the PCA after 30 ms)."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    for _ in range(3):
        qapp.processEvents()


def brute_inside(x: float, y: float, poly) -> bool:
    """Even-odd rule, one point at a time."""
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def star(cx, cy, r_out, r_in, n=5):
    """A concave polygon of 2n vertices."""
    a = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    r = np.where(np.arange(2 * n) % 2, r_in, r_out)
    return [(float(cx + ri * np.cos(t)), float(cy + ri * np.sin(t))) for ri, t in zip(r, a)]


# ---- model
def test_cells_combine_with_the_selection(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    seen = []
    s.subscribe(seen.append)
    a, b = np.arange(0, 100), np.arange(50, 150)
    epoch = s.gate_epoch
    s.select_cells(a)
    assert s.mode == "cells" and set(np.flatnonzero(s.cell_mask)) == set(a) and s.gate_epoch == epoch + 1
    s.select_cells(b, "add")
    assert set(np.flatnonzero(s.cell_mask)) == set(range(150)) and s.gate_epoch == epoch + 1
    s.select_cells(np.arange(0, 20), "remove")
    assert set(np.flatnonzero(s.cell_mask)) == set(range(20, 150))
    s.select_cells(np.arange(140, 200), "intersect")
    assert set(np.flatnonzero(s.cell_mask)) == set(range(140, 150))
    counts = s.selected_counts()
    np.testing.assert_array_equal(counts[:len(s.counts)], np.bincount(s.codes[140:150], minlength=len(s.counts)))
    # the cells of the selected clusters count
    s.select_clusters([2])
    assert s.mode == "clusters" and s.cell_mask is None and s.gate_epoch == epoch + 2
    gate = np.arange(0, 1000)
    s.select_cells(gate, "intersect")
    want = set(np.flatnonzero(s.codes[:1000] == 2))
    assert set(np.flatnonzero(s.cell_mask)) == want and s.clusters == set()
    # nothing selected: add and intersect take the gate (intersect then ends the older gates), remove gives nothing
    s.clear_selection()
    assert s.selection_mask() is None and s.mode == "clusters"
    epoch = s.gate_epoch
    s.select_cells(a, "intersect")
    assert set(np.flatnonzero(s.cell_mask)) == set(a) and s.gate_epoch == epoch + 1
    s.clear_selection()
    s.select_cells(a, "remove")
    assert not s.cell_mask.any()
    s.set_combine("add")
    s.select_cells(a)
    assert set(np.flatnonzero(s.cell_mask)) == set(a)
    with pytest.raises(ValueError):
        s.select_cells(a, "xor")
    with pytest.raises(ValueError):
        s.set_combine("xor")
    assert set(seen) == {SELECTION}
    # a cell selection survives a change of clustering
    s.set_clustering("computed")
    assert s.mode == "cells" and set(np.flatnonzero(s.cell_mask)) == set(a)


# ---- views
@pytest.fixture
def window(qapp, inputs_dir, tmp_path):
    w = RefineWindow(Session(read_inputs(inputs_dir)), tmp_path / "result.json")
    w.resize(1600, 1000)
    w.show()
    settle(qapp)
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


def draw_gate(plot, poly, qapp):
    for x, y in poly:
        plot.add_vertex(x, y)
    plot.close_gate()
    settle(qapp)


def test_a_gate_selects_the_cells_inside_against_brute_force(window, qapp):
    plot, s = window.plots[1], window.s                 # two markers (the UMAP is in plot 1)
    cx, cy = float(np.median(plot.px)), float(np.median(plot.py))
    poly = star(cx, cy, 1.5, 0.6)
    assert len(poly) == 10
    draw_gate(plot, poly, qapp)
    want = {int(c) for c, x, y in zip(plot.cells, plot.px, plot.py) if brute_inside(x, y, poly)}
    assert len(want) > 50
    assert set(np.flatnonzero(s.cell_mask).tolist()) == want
    assert s.mode == "cells" and plot.gate_item.isVisible() and not plot.gate_button.isChecked()
    assert "Mode: cells" in window.control.mode.text() and f"{len(want):,} cells" in window.control.selection.text()
    # sizes: the selected fraction of each cluster
    frac = window.sizes.fraction
    rows = s.rows()                                        # the order of the sizes
    np.testing.assert_allclose(frac, np.bincount(s.codes[list(want)], minlength=len(s.counts))[rows] / s.counts[rows])
    # a second gate on another plot that adds keeps the first polygon; a click on a cluster removes both
    other = window.plots[3]
    window.control.combine.setCurrentIndex(window.control.combine.findData("add"))
    draw_gate(other, star(float(np.median(other.px)), float(np.median(other.py)), 1.0, 0.4), qapp)
    assert plot.gate_item.isVisible() and other.gate_item.isVisible()
    assert s.cell_mask.sum() > len(want)
    s.select_clusters([1])
    settle(qapp)
    assert not plot.gate_item.isVisible() and not other.gate_item.isVisible() and s.mode == "clusters"


def test_a_cancelled_or_too_small_gate_changes_nothing(window, qapp):
    plot, s = window.plots[0], window.s
    plot.add_vertex(0, 0)
    plot.add_vertex(1, 0)
    plot.cancel_gate()
    assert plot.poly is None and not plot.gate_button.isChecked() and s.mode == "clusters"
    plot.add_vertex(0, 0)
    plot.add_vertex(1, 1)
    plot.close_gate()                                    # two vertices: no polygon
    assert s.selection_mask() is None and not plot.gate_item.isVisible()


def test_density_gate_keeps_dense_pixels(window, qapp):
    plot, s = window.plots[2], window.s                  # coloured by density
    assert plot.colour() == "density"
    plot.set_threshold(40)
    settle(qapp)
    (x0, x1), (y0, y1) = plot.vb.viewRange()
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]      # the whole view
    cells = plot.gate_cells(poly)
    _, _, _, _, w, h = plot.key
    ix = np.floor((plot.px - plot.key[0]) * (w / (plot.key[1] - plot.key[0]))).astype(int)
    iy = np.floor((plot.py - plot.key[2]) * (h / (plot.key[3] - plot.key[2]))).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    dense = np.zeros(len(plot.px), bool)
    dense[ok] = plot.density[iy[ok] * w + ix[ok]] >= 0.4
    inside = np.array([brute_inside(x, y, poly) for x, y in zip(plot.px, plot.py)])
    assert set(cells.tolist()) == set(plot.cells[inside & dense].tolist())
    assert 0 < len(cells) < inside.sum()


def test_selected_cells_are_drawn_on_top(window, qapp):
    plot, s = window.plots[0], window.s
    s.select_clusters([3])
    settle(qapp)
    sel = s.codes[plot.cells] == 3
    sub = np.flatnonzero(sel)
    x0, x1, y0, y1, w, h = plot.key
    t, _ = raster(plot.px[sub], plot.py[sub], (x0, y0, x1, y1), w, h)
    rgba = plot.img.image.reshape(-1, 4)
    assert (t >= 0).sum() > 0
    assert (rgba[t >= 0] == window.lut[3]).all()         # no selected cell hidden by a grey one
    others = (plot.owner >= 0) & (t < 0)
    assert (rgba[others] == DIM).all()
    # with enlarged dots too
    plot.enlarge.setChecked(True)
    settle(qapp)
    rgba = plot.img.image.reshape(-1, 4)
    assert (rgba[t >= 0] == window.lut[3]).all()


def test_pca_frozen_while_its_gate_holds(window, qapp):
    pca, s = window.pca, window.s
    settle(qapp)
    cells, axes = pca.cells.copy(), pca.fitted.axes.copy()
    pca.add_vertex(-1, -1)
    assert pca.frozen_gate and pca.follow.text() == "Frozen (gate)" and not pca.follow.isChecked()
    for x, y in ((1, -1), (1, 1), (-1, 1)):
        pca.add_vertex(x, y)
    pca.close_gate()
    settle(qapp)
    assert s.mode == "cells" and pca.frozen_gate and "frozen" in pca.state.text()
    np.testing.assert_array_equal(pca.cells, cells)       # same cells and axes while the gate holds
    np.testing.assert_array_equal(pca.fitted.axes, axes)
    gated = s.cell_mask.copy()
    # Following: the polygon goes, the selection stays, the PCA shows the selected cells
    pca.follow.setChecked(True)
    settle(qapp)
    assert not pca.frozen_gate and not pca.gate_item.isVisible()
    np.testing.assert_array_equal(s.cell_mask, gated)
    assert set(pca.cells.tolist()) == set(np.flatnonzero(gated).tolist())
    # a gate that replaces, drawn elsewhere, ends the freeze of a PCA gate
    s.set_combine("replace")
    pca.add_vertex(-1, -1)
    for x, y in ((1, -1), (1, 1), (-1, 1)):
        pca.add_vertex(x, y)
    pca.close_gate()
    settle(qapp)
    assert pca.frozen_gate
    plot = window.plots[0]
    draw_gate(plot, star(float(np.median(plot.px)), float(np.median(plot.py)), 1.5, 0.6), qapp)
    assert not pca.frozen_gate and pca.follow.isChecked() and not pca.gate_item.isVisible()
    # a cancelled first gate unfreezes
    pca.add_vertex(0, 0)
    assert pca.frozen_gate
    pca.cancel_gate()
    settle(qapp)
    assert not pca.frozen_gate and pca.follow.text() == "Following"

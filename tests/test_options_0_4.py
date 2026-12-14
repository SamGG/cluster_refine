"""Options of 0.4.0: paste with order, defaults, arrow keys, clustered columns, contour lines, rows of the
confusion matrix."""
import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt

from cluster_refine import read_inputs
from cluster_refine.model.contour import (SAMPLE, balanced_sample, density_grid, hdr_levels, share)
from cluster_refine.model.orders import hclust_order
from cluster_refine.model.session import Session
from cluster_refine.views.plot2d import Plot2D
from cluster_refine.views.window import RefineWindow

from test_edit_views import settle


@pytest.fixture
def window(qapp, inputs_dir):
    w = RefineWindow(Session(read_inputs(inputs_dir)), None, None)
    w.resize(1600, 1000)
    w.show()
    settle(qapp)
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


@pytest.fixture
def s(inputs_dir):
    return Session(read_inputs(inputs_dir))


# ---- paste: the pasted markers at the top
def test_paste_with_all_or_none_checked_uses_the_pasted_order(window, qapp):
    c, s = window.control, window.s
    names = s.inputs.names
    c.check_all(Qt.CheckState.Checked)
    settle(qapp, 250)
    c.paste_markers(f"{names[4]}\n{names[1]}")
    settle(qapp, 250)
    assert s.marker_order[:2] == [4, 1] and s.markers_on == [4, 1]
    assert s.marker_order[2:] == [0, 2, 3, 5]
    c.check_all(Qt.CheckState.Unchecked)
    settle(qapp, 250)
    c.paste_markers(f"{names[3]}\t{names[0]}")
    settle(qapp, 250)
    assert s.marker_order[:2] == [3, 0] and s.markers_on == [3, 0]


def test_paste_with_some_checked_keeps_the_current_order(window, qapp):
    c, s = window.control, window.s
    names = s.inputs.names
    c.check_all(Qt.CheckState.Unchecked)
    c.markers.item(2).setCheckState(Qt.CheckState.Checked)
    settle(qapp, 250)
    c.paste_markers(f"{names[5]}\n{names[1]}")             # list order: 1 before 5
    settle(qapp, 250)
    assert s.marker_order[:2] == [1, 5] and s.markers_on == [1, 5]
    assert [c.markers.item(i).checkState() == Qt.CheckState.Checked for i in range(6)] == [True] * 2 + [False] * 4


# ---- defaults
def test_defaults(window):
    assert window.confusion.mode() == "row"
    assert not window.parallel.layers["violins"].isChecked() and window.parallel.layers["lines"].isChecked()
    assert window.s.combine == "intersect" and window.control.combine.currentData() == "intersect"
    assert window.s.column_order == "markers" and window.heatmap.column_actions["markers"].isChecked()


# ---- arrow keys
def test_step_cluster_follows_the_rows(s):
    rows = [int(c) for c in s.rows()]
    s.select_clusters([rows[0]])
    assert not s.step_cluster(-1) and s.clusters == {rows[0]}        # stops at the first row
    assert s.step_cluster(1) and s.clusters == {rows[1]}
    s.select_clusters([rows[-1]])
    assert not s.step_cluster(1) and s.clusters == {rows[-1]}        # and at the last one
    assert s.step_cluster(-1) and s.clusters == {rows[-2]}
    s.select_clusters(rows[:2])
    assert not s.step_cluster(1) and s.clusters == set(rows[:2])     # two clusters: nothing
    s.select_cells(np.arange(10), "replace")
    assert not s.step_cluster(1) and s.mode == "cells"                # cell mode: nothing
    s.clear_selection()
    assert not s.step_cluster(1)


def test_end_cluster_goes_to_the_first_or_last_row(s):
    rows = [int(c) for c in s.rows()]
    assert s.end_cluster(True) and s.clusters == {rows[-1]}           # nothing selected: works too
    assert not s.end_cluster(True)                                    # already there
    assert s.end_cluster(False) and s.clusters == {rows[0]}
    s.select_clusters(rows[1:3])
    assert not s.end_cluster(False) and s.clusters == set(rows[1:3])  # two clusters: nothing
    s.select_cells(np.arange(10), "replace")
    assert not s.end_cluster(True) and s.mode == "cells"


def test_keys_of_the_heatmap_the_parallel_coordinates_and_the_tree(window, qapp):
    s = window.s
    rows = [int(c) for c in s.rows()]
    s.select_clusters([rows[2]])
    window.parallel.keys["down"].activated.emit()
    assert s.clusters == {rows[3]}
    window.tree.keys["up"].activated.emit()
    window.heatmap.keys["up"].activated.emit()
    assert s.clusters == {rows[1]}
    window.heatmap.keys["end"].activated.emit()
    assert s.clusters == {rows[-1]}
    window.tree.keys["home"].activated.emit()
    assert s.clusters == {rows[0]}
    want = {"up": Qt.Key.Key_Up, "down": Qt.Key.Key_Down, "home": Qt.Key.Key_Home, "end": Qt.Key.Key_End}
    for view in (window.heatmap, window.parallel, window.tree):
        assert view.pw.focusPolicy() == Qt.FocusPolicy.ClickFocus
        assert {k: sc.key()[0].key() for k, sc in view.keys.items()} == want
        assert all(k.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut for k in view.keys.values())


# ---- columns ordered by a clustering of the markers
def test_hierarchical_columns(window, qapp):
    s, h, p = window.s, window.heatmap, window.parallel
    order = list(s.marker_order)
    h.column_actions["hierarchical"].setChecked(True)
    settle(qapp)
    cols = s.markers_on
    points = (s.median[s.present][:, cols] / s.iqr_marker[cols]).T
    want = [cols[i] for i in hclust_order(points)]
    assert s.column_order == "hierarchical" and s.columns() == want and sorted(want) == sorted(cols)
    assert p.markers == want and s.marker_order == order and s.markers_on == cols   # the list does not change
    h.move_column(0, 3)
    p.move_axis(0, 3)
    assert s.marker_order == order                                    # no dragging then
    s.set_markers(cols[:4])
    settle(qapp)
    assert sorted(s.columns()) == sorted(cols[:4]) and p.markers == s.columns()
    s.set_column_order("markers")
    settle(qapp)
    assert s.columns() == s.markers_on and h.column_actions["markers"].isChecked()
    h.move_column(0, 2)
    assert s.marker_order != order                                    # dragging again
    with pytest.raises(ValueError):
        s.set_column_order("random")


# ---- contour lines
def test_balanced_sample_shares_the_cells():
    assert share(np.array([0, 10, 20, 30]), 100) == 30                # everything fits
    assert share(np.array([0, 10, 1000, 1000]), 1010) == 500          # small clusters give all they have
    codes = np.repeat(np.arange(1, 5), [50, 20_000, 20_000, 20_000])
    np.random.default_rng(0).shuffle(codes)
    idx = balanced_sample(codes)
    n = np.bincount(codes[idx], minlength=5)
    assert len(idx) <= SAMPLE and n[1] == 50 and n[2] == n[3] == n[4] and len(idx) > SAMPLE - 10


def test_levels_hold_their_fraction_of_the_cells():
    rng = np.random.default_rng(1)
    x, y = rng.normal(0, 1, 40_000), rng.normal(0, 2, 40_000)
    z, (x0, y0, x1, y1) = density_grid(x, y)
    n = z.shape[0]
    ix = np.clip(((x - x0) / (x1 - x0) * n).astype(int), 0, n - 1)
    iy = np.clip(((y - y0) / (y1 - y0) * n).astype(int), 0, n - 1)
    at = z[iy, ix]
    levels = hdr_levels(z)
    assert levels[0] > levels[1] > levels[2] > 0
    for level, p in zip(levels, (0.5, 0.8, 0.95)):
        assert abs((at >= level).mean() - p) < 0.03
    assert density_grid(x[:10], y[:10]) is None                      # too few cells


def test_contour_lines_are_where_the_cells_are():
    rng = np.random.default_rng(2)
    x, y = rng.normal(5, 0.5, 20_000), rng.normal(-3, 0.5, 20_000)
    x = np.concatenate([x, rng.uniform(0, 10, 200)])              # a few cells far away
    y = np.concatenate([y, rng.uniform(-8, 2, 200)])
    grid = density_grid(x, y)
    lx, ly = Plot2D.contour_lines(grid, hdr_levels(grid[0])[0])
    ok = np.isfinite(lx)
    assert ok.sum() > 10
    assert abs(np.mean(lx[ok]) - 5) < 0.2 and abs(np.mean(ly[ok]) + 3) < 0.2     # x and y not swapped
    assert np.max(np.hypot(lx[ok] - 5, ly[ok] + 3)) < 1.5


def test_contours_on_the_plot_that_follows_the_pca(window, qapp):
    s = window.s
    follow = window.plots[4]
    settle(qapp)
    assert follow.contours.isChecked() and not any(p.contours.isChecked() for p in window.plots[:4])
    assert all(item.isVisible() for item in follow.contour_items)
    assert not any(item.isVisible() for p in window.plots[:4] for item in p.contour_items)
    assert follow.contour_source() == "balanced" and len(follow.contour_cells()) <= SAMPLE    # the default
    before = follow.contour_cells()
    s.select_clusters([int(s.present[0])])
    settle(qapp)
    np.testing.assert_array_equal(follow.contour_cells(), before)    # the sample does not follow the selection
    follow.contour_sources["grey"].setChecked(True)
    settle(qapp)
    sel = s.selection_mask()
    assert follow._contour_key[2] == "grey"
    assert set(follow.contour_cells().tolist()) == set(np.flatnonzero(~sel).tolist())
    s.select_clusters([int(s.present[1])])
    settle(qapp)
    assert follow._contour_key[4] == s.sel_version                    # the grey cells changed
    follow.contours.setChecked(False)
    settle(qapp)
    assert not any(item.isVisible() for item in follow.contour_items)


# ---- confusion matrix: rows
def test_confusion_rows_select_their_cluster(window, qapp):
    v, s = window.confusion, window.s
    settle(qapp)
    rows = [int(c) for c in v.c.rows]
    i = next(k for k, c in enumerate(rows) if c > 0)
    pos = v.vb.mapViewToScene(pg.Point(-0.5, i + 0.5))
    assert v.row_at_margin(pos) == i
    assert v.row_at_margin(v.vb.mapViewToScene(pg.Point(0.5, i + 0.5))) is None   # a square, not the margin
    v.select_row(i)
    assert s.clusters == {rows[i]} and s.mode == "clusters"
    j = next(k for k, c in enumerate(rows) if c > 0 and k != i)
    v.select_row(j, add=True)
    assert s.clusters == {rows[i], rows[j]}
    settle(qapp)
    assert len(v.marks.data) == 2

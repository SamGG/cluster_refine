"""Spanning tree, violins and boxes (model), and the two views."""
import itertools

import numpy as np
import pyqtgraph as pg
import pytest

from cluster_refine import read_inputs
from cluster_refine.model.session import Session
from cluster_refine.model.tree import hops, layout, mst
from cluster_refine.model.violin import (background, cells_in_boxes, clusters_in_boxes, coarse, selection_hist,
                                         shape)
from cluster_refine.views import parallel
from cluster_refine.views.window import RefineWindow

from test_edit_views import settle


# ---- model: tree
def total(points, edges):
    return sum(np.linalg.norm(points[a] - points[b]) for a, b in edges)


def brute_mst_length(points):
    """Kruskal on every pair, for a small check."""
    k = len(points)
    parent = list(range(k))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    out = 0.0
    for a, b in sorted(itertools.combinations(range(k), 2),
                       key=lambda e: np.linalg.norm(points[e[0]] - points[e[1]])):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
            out += np.linalg.norm(points[a] - points[b])
    return out


def test_mst_is_minimal_and_a_tree():
    rng = np.random.default_rng(3)
    for k in (1, 2, 5, 30):
        p = rng.normal(size=(k, 4))
        e = mst(p)
        assert len(e) == k - 1
        if k > 1:
            assert np.isfinite(hops(e, k)).all()          # connected
            assert total(p, e) == pytest.approx(brute_mst_length(p))


def test_layout_gives_even_edges_and_keeps_places():
    rng = np.random.default_rng(4)
    p = rng.normal(size=(25, 3))
    e = mst(p)
    xy = layout(e, 25)
    lengths = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    assert lengths.std() / lengths.mean() < 0.35
    # a new node attached to node 0: the others barely move
    p2 = np.vstack([p, p[0] + 0.01])
    e2 = mst(p2)
    prev = np.vstack([xy, [np.nan, np.nan]])
    xy2 = layout(e2, 26, prev)
    assert np.median(np.linalg.norm(xy2[:25] - xy, axis=1)) < 0.25 * lengths.mean()


# ---- model: violins and boxes
def test_violin_shapes_and_background():
    h = np.zeros((2, 1024))
    h[0, 100:116] = 5
    v = shape(h)
    assert v.shape == (2, 128) and v[0].max() == pytest.approx(1) and (v[1] == 0).all()
    assert coarse(h)[0].sum() == h[0].sum()
    H = np.zeros((1, 3, 8), np.int32)
    H[0, 1, 0] = 2000                      # a large cluster
    H[0, 2, 7] = 100                       # a small one
    counts = np.array([0, 2000, 100])
    assert background(H, counts, False)[0, 0] == 2000
    b = background(H, counts, True, cap=500)
    assert b[0, 0] == pytest.approx(500) and b[0, 7] == pytest.approx(100)


def test_boxes_select_like_brute_force():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 3000)).astype(np.float32)
    boxes = {0: (-0.5, 1.0), 2: (0.0, 2.0)}
    expected = np.flatnonzero((x[0] >= -0.5) & (x[0] <= 1.0) & (x[2] >= 0) & (x[2] <= 2))
    assert (cells_in_boxes(x, boxes) == expected).all()
    assert len(cells_in_boxes(x, {})) == 3000
    median = np.array([[0, 0], [0.5, 1.0], [2.0, 1.0], [0.2, 3.0]])
    assert clusters_in_boxes(median, np.array([1, 2, 3]), {0: (0, 1), 1: (0.5, 1.5)}) == [1]
    bins = np.array([[0, 1, 1, 3]], np.uint16)
    assert (selection_hist(bins, np.array([True, True, False, True]), [0], 4) == [[1, 1, 0, 1]]).all()


# ---- views
@pytest.fixture
def window(qapp, inputs_dir):
    w = RefineWindow(Session(read_inputs(inputs_dir)), None, None)
    w.resize(1600, 1000)
    w.show()
    settle(qapp)
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


def test_tree_nodes_select_and_follow_edits(window, qapp):
    t, s = window.tree, window.s
    assert list(t.codes) == list(s.present) and len(t.edges) == len(s.present) - 1
    c = int(s.present[2])
    i = list(t.codes).index(c)
    scene = t.vb.mapViewToScene(pg.Point(*t.xy[i]))
    assert t.node_at(scene) == c
    s.select_clusters([c])
    settle(qapp)
    before = dict(t.pos)
    s.select_clusters([int(s.present[0]), int(s.present[1])])
    s.merge()
    settle(qapp)
    assert len(t.codes) == len(before) - 1
    moved = [np.linalg.norm(t.pos[k] - before[k]) for k in t.pos]
    assert np.median(moved) < 1.0                       # the others stay about where they were
    s.set_markers([0])
    settle(qapp)
    assert len(t.edges) == len(s.present) - 1
    s.set_markers([])
    settle(qapp)
    assert len(t.codes) and t.state.text() == "no marker in use"


def test_parallel_lines_violins_and_picking(window, qapp, monkeypatch):
    monkeypatch.setattr(parallel, "MAX_VIOLINS", 3)
    p, s = window.parallel, window.s
    assert p.markers == s.markers_on
    c = int(s.present[3])
    k = 1
    scene = p.vb.mapViewToScene(pg.Point(k, float(s.median[c, p.markers[k]])))
    assert p.line_at(scene) is not None
    s.select_clusters([int(c) for c in s.present[:5]])
    settle(qapp)
    assert "first 3" in p.state.text()
    for a in p.layers.values():                          # every layer off, then on again
        a.setChecked(False)
    p.balanced.setChecked(False)
    for a in p.layers.values():
        a.setChecked(True)
    settle(qapp)
    s.select_cells(np.arange(100), "replace")
    settle(qapp)
    assert p.selection_hist().sum() == 100 * len(p.markers)


def test_boxes_select_cells_and_follow_their_edits(window, qapp):
    p, s = window.parallel, window.s
    assert p.box_mode.currentText() == "clusters"          # the default
    p.box_mode.setCurrentText("cells")
    j0, j1 = p.markers[0], p.markers[2]
    p.add_box(0, 0.0, 3.0)
    settle(qapp)
    x = s.inputs.x
    assert (np.flatnonzero(s.cell_mask) == np.flatnonzero((x[j0] >= 0) & (x[j0] <= 3))).all()
    p.add_box(2, -1.0, 2.0)                              # a second box: cells inside both
    settle(qapp)
    both = (x[j0] >= 0) & (x[j0] <= 3) & (x[j1] >= -1) & (x[j1] <= 2)
    assert (s.cell_mask == both).all() and len(p.boxes) == 2
    p.boxes[2].setPos(pg.Point(2 - 0.16, 0.0))   # moved: the gate is redone
    settle(qapp)
    lo, hi = p.boxes[2].limits()
    assert (lo, hi) == pytest.approx((0.0, 3.0))
    assert (s.cell_mask == ((x[j0] >= 0) & (x[j0] <= 3) & (x[j1] >= lo) & (x[j1] <= hi))).all()
    p.remove_box(p.boxes[2])
    settle(qapp)
    assert (np.flatnonzero(s.cell_mask) == np.flatnonzero((x[j0] >= 0) & (x[j0] <= 3))).all()
    s.select_clusters([1])                               # another selection: the boxes go
    settle(qapp)
    assert not p.boxes


def test_boxes_select_clusters_by_median(window, qapp):
    p, s = window.parallel, window.s
    p.box_mode.setCurrentText("clusters")
    j = p.markers[1]
    p.add_box(1, 2.0, 5.0)
    settle(qapp)
    med = s.median[s.present, j]
    assert s.clusters == {int(c) for c in s.present[(med >= 2) & (med <= 5)]}
    assert p.boxes                                       # its own selection keeps it

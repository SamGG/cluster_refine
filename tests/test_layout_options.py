"""Marker order, row orders, colours along the tree, axis lists, swapped axes, density width, start options."""
import numpy as np
import pytest
from PySide6.QtCore import Qt

from cluster_refine import read_inputs
from cluster_refine.model.colours import distinct, lab
from cluster_refine.model.orders import hclust_order, tree_order
from cluster_refine.model.session import ROWS, Session
from cluster_refine.model.tree import mst
from cluster_refine.views.common import palette
from cluster_refine.views.plot2d import box_sum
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


# ---- model
def test_tree_order_reads_a_path_in_one_run():
    edges = np.array([[0, 3], [3, 1], [1, 4], [4, 2]])           # the path 0-3-1-4-2
    order = list(tree_order(edges, 5))
    assert order in ([0, 3, 1, 4, 2], [2, 4, 1, 3, 0])
    edges = np.array([[0, 1], [1, 2], [2, 3], [1, 4]])           # a short branch (4) off the path
    order = list(tree_order(edges, 5))
    assert sorted(order) == list(range(5))
    assert order.index(4) == order.index(1) + 1                 # the short branch first, then the long one


def test_hclust_keeps_groups_together():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(6, 3))
    b = rng.normal(size=(5, 3)) + 20
    order = list(hclust_order(np.vstack([a, b])))
    assert sorted(order) == list(range(11))
    side = [i < 6 for i in order]
    assert side == sorted(side, reverse=True) or side == sorted(side)


def test_neighbours_along_the_tree_get_different_colours():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(30, 5))
    edges = mst(p)
    cand = palette(39)[1:]
    pick = distinct(edges, 30, cand)
    assert len(set(pick.tolist())) == 30
    pts = lab(cand[:, :3])
    gap = np.linalg.norm(pts[pick[edges[:, 0]]] - pts[pick[edges[:, 1]]], axis=1)
    plain = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)     # colours by number
    assert gap.min() > 25 and gap.min() > plain.min()
    kept = distinct(edges, 30, cand, fixed={0: int(pick[0]), 5: int(pick[5])})
    assert kept[0] == pick[0] and kept[5] == pick[5]


def test_marker_order_and_row_orders(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    seen = []
    s.subscribe(seen.append)
    s.move_marker(0, 3)
    assert s.markers_on[:4] == [1, 2, 3, 0] and sorted(s.marker_order) == list(range(len(s.inputs.markers)))
    s.set_markers([0, 2, 5])
    assert s.markers_on == [2, 0, 5]                             # in the order of marker_order
    s.move_marker(5, 0)
    assert s.markers_on == [5, 2, 0]
    with pytest.raises(ValueError):
        s.set_marker_order([0, 0, 1])
    for how in ("number", "tree", "hierarchical"):
        s.set_row_order(how)
        assert sorted(s.rows().tolist()) == sorted(s.present.tolist())
    assert list(s.rows()) != [] and ROWS in seen
    s.set_row_order("number")
    assert (s.rows() == s.present).all()
    s.set_spread("q05-q95")
    assert s.spread_name == "q05-q95"


def test_umap_and_tsne_places():
    from types import SimpleNamespace as E

    from cluster_refine.views.window import embedding_places
    two = ("M1", "M2")
    umap = E(name="UMAP", axes=["u1", "u2"])
    tsne = E(name="t-SNE", axes=["t1", "t2"])
    pca = E(name="PCA", axes=["p1", "p2"])
    assert embedding_places([], two) == (two, two, two)
    assert embedding_places([tsne, umap], two) == (("u1", "u2"), ("t1", "t2"), ("u1", "u2"))
    assert embedding_places([pca, tsne], two) == (("p1", "p2"), ("t1", "t2"), ("t1", "t2"))
    assert embedding_places([tsne], two) == (two, ("t1", "t2"), ("t1", "t2"))
    assert embedding_places([umap], two) == (("u1", "u2"), two, ("u1", "u2"))
    assert embedding_places([pca], two) == (two, ("p1", "p2"), ("p1", "p2"))
    assert embedding_places([E(name="opt_tSNE", axes=["a", "b"])], two)[1] == ("a", "b")


# ---- views
def test_columns_and_axes_move_markers_everywhere(window, qapp):
    s, names = window.s, window.s.inputs.names
    window.heatmap.move_column(0, 3)                            # the first column into the gap before the 4th
    settle(qapp)
    assert s.markers_on[:3] == [1, 2, 0]
    assert window.parallel.markers[:3] == [1, 2, 0]
    assert [window.control.markers.item(i).text() for i in range(3)] == [names[1], names[2], names[0]]
    window.parallel.move_axis(2, 0)                             # back to the front
    settle(qapp)
    assert s.markers_on[:3] == [0, 1, 2]
    # moving an item of the control list changes the order too
    lw = window.control.markers
    item = lw.takeItem(0)
    lw.insertItem(2, item)
    window.control._markers_chosen()
    settle(qapp)
    assert s.marker_order[:3] == [1, 2, 0] and s.markers_on[:3] == [1, 2, 0]


def test_heatmap_rows_follow_the_order(window, qapp):
    s, h = window.s, window.heatmap
    assert s.row_order == "tree" and h.order.currentText() == "spanning tree"
    h.order.setCurrentIndex(2)
    settle(qapp)
    assert s.row_order == "hierarchical"
    h.select_row(0)
    assert s.clusters == {int(s.rows()[0])}


def test_colours_differ_along_the_tree_and_follow_edits(window, qapp):
    s, lut = window.s, window.lut
    codes = s.present
    pts = lab(lut[codes][:, :3])
    edges = mst(s.median[codes][:, s.markers_on] / s.iqr_marker[s.markers_on])
    gap = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    assert gap.min() > 20
    before = {int(c): tuple(lut[c]) for c in codes}
    s.select_cells(np.flatnonzero(s.codes == codes[0])[:30])
    new = s.new_cluster()
    settle(qapp)
    assert all(tuple(lut[c]) == before[c] for c in before)     # the others keep their colour
    assert tuple(lut[new]) not in before.values()


def test_umap_first_tooltips_off_and_axis_lists(window, qapp):
    s, names = window.s, window.s.inputs.names
    assert window.plots[0].cx.currentText() == "umap 1"
    assert not window.show_tips.isChecked() and window._tips_filter is not None
    assert all(p.enlarge.isChecked() for p in window.plots + [window.pca])
    p = window.plots[3]
    items = [p.cx.itemText(i) for i in range(p.cx.count())]
    assert items[:len(names)] == names and items[-2:] == ["umap 1", "umap 2"]
    s.set_markers([3, 4])
    settle(qapp)
    items = [p.cx.itemText(i) for i in range(p.cx.count())]
    assert items[:2] == [names[3], names[4]] and items[-2:] == ["umap 1", "umap 2"]
    window.used_first.setChecked(False)
    items = [p.cx.itemText(i) for i in range(p.cx.count())]
    assert items[:2] == ["umap 1", "umap 2"]


def test_swap_axes_and_density_width(window, qapp):
    p = window.plots[3]
    x, y = p.cx.currentText(), p.cy.currentText()
    p.swap_axes()
    settle(qapp)
    assert (p.cx.currentText(), p.cy.currentText()) == (y, x)
    a = np.arange(20, dtype=np.float32).reshape(4, 5)
    brute = np.array([[a[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].sum() for j in range(5)] for i in range(4)])
    assert np.allclose(box_sum(a, 3), brute)
    p.set_colour("density")
    p.set_density_width(5)
    settle(qapp)
    assert p.width_box.value() == 5 and p.density is not None


def test_pca_vectors_survive_a_change_before_drawing(window, qapp):
    pca = window.pca
    settle(qapp, 200)
    pca.vectors = []                                           # a new fit, not drawn yet
    pca.orient_vectors()                                       # used to raise IndexError
    pca.vectors = [("a", 1.0, 0.0)] * 10
    pca.orient_vectors()

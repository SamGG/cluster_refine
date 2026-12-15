"""Options of 0.5.0: transparent cluster colours (blended cells), the scale of the cluster sizes, a new drawing
order of the cells; the default box mode of the parallel coordinates, the heights of the control panel."""
import numpy as np
import pytest

from cluster_refine import read_inputs
from cluster_refine.model.raster import blend
from cluster_refine.model.session import ORDER, Session
from cluster_refine.views.sizes import DEFAULT_SCALE, count_ticks, scaled
from cluster_refine.views.window import DEFAULT_ALPHA, RefineWindow

from test_edit_views import settle

WHITE = np.full((1, 4), 255, np.uint8)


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


# ---- blending
def under(w, h):
    return np.repeat(WHITE, w * h, axis=0)


def test_one_cell_gives_alpha_times_its_colour_over_white():
    out = blend(np.array([0]), np.array([[0, 0, 0]]), under(2, 1), 2, 1, 0.2)
    assert tuple(out[0]) == (204, 204, 204, 255)        # 255 * (1 - 0.2)
    assert tuple(out[1]) == (255, 255, 255, 255)        # no cell: the image below


def test_n_cells_of_one_colour_give_one_minus_the_power():
    out = blend(np.zeros(5, np.int32), np.zeros((5, 3)), under(1, 1), 1, 1, 0.2)
    a = 1 - 0.8 ** 5
    assert out[0, 0] == round(255 * (1 - a))


def test_two_colours_in_a_pixel_give_their_mean_whatever_the_order():
    rgb = np.array([[255, 0, 0], [0, 0, 255]])
    one = blend(np.array([0, 0]), rgb, under(1, 1), 1, 1, 1.0)
    two = blend(np.array([0, 0]), rgb[::-1], under(1, 1), 1, 1, 1.0)
    assert tuple(one[0, :3]) == (128, 0, 128) and np.array_equal(one, two)


def test_an_enlarged_cell_covers_a_square_of_3_pixels():
    w = h = 5
    out = blend(np.array([2 * w + 2]), np.array([[0, 0, 0]]), under(w, h), w, h, 1.0, width=3).reshape(h, w, 4)
    dark = out[:, :, 0] == 0
    assert dark[1:4, 1:4].all() and dark.sum() == 9


def test_the_image_below_shows_through():
    grey = np.full((1, 4), 225, np.uint8)
    grey[0, 3] = 255
    out = blend(np.array([0]), np.array([[0, 0, 0]]), grey, 1, 1, 0.5)
    assert out[0, 0] == 112 or out[0, 0] == 113


# ---- transparency in the views
def test_transparency_is_off_by_default_with_an_opacity_of_0_2(window):
    assert not window.transparent.isChecked() and window.alpha() is None
    box = window.alpha_box
    assert box.value() == pytest.approx(DEFAULT_ALPHA) == pytest.approx(0.2)
    assert (box.minimum(), box.maximum(), box.singleStep()) == (0.0, 1.0, 0.05)


def drawn(plot, alpha):
    """The image of a plot drawn now with an opacity (no event in between, so the same size)."""
    plot.set_alpha(alpha)
    plot.redraw()
    return plot.img.image.copy()


def test_transparency_changes_the_plots_and_the_pca_only(window, qapp):
    plot, pca = window.plots[0], window.pca
    for view in (plot, pca):
        assert not np.array_equal(drawn(view, None), drawn(view, 0.2))
        drawn(view, None)
    sizes_before = [b.color().alpha() for b in window.sizes.bars.opts["brushes"]]
    window.transparent.setChecked(True)
    settle(qapp, 120)
    assert plot.alpha == pytest.approx(0.2) and pca.alpha == pytest.approx(0.2)
    assert all(p.alpha == pytest.approx(0.2) for p in window.plots)
    assert {b.color().alpha() for b in window.tree.nodes.data["brush"]} == {255}     # the tree stays opaque
    assert [b.color().alpha() for b in window.sizes.bars.opts["brushes"]] == sizes_before == [255] * len(
        sizes_before)
    assert not hasattr(window.parallel, "alpha") and not hasattr(window.tree, "alpha")
    window.alpha_box.setValue(0.5)
    settle(qapp, 120)
    assert plot.alpha == pytest.approx(0.5)
    assert {b.color().alpha() for b in window.tree.nodes.data["brush"]} == {255}
    window.transparent.setChecked(False)
    settle(qapp, 120)
    assert plot.alpha is None and pca.alpha is None
    assert {b.color().alpha() for b in window.tree.nodes.data["brush"]} == {255}


def test_the_cell_under_the_mouse_does_not_depend_on_transparency(window, qapp):
    plot = window.plots[0]
    for select in (False, True):
        if select:
            window.s.select_clusters([int(window.s.present[0])])
        drawn(plot, None)
        shown = plot.shown.copy()
        drawn(plot, 0.2)
        assert np.array_equal(plot.shown, shown)


def test_with_a_selection_the_grey_cells_stay_opaque(window, qapp):
    s, plot = window.s, window.plots[0]
    s.select_clusters([int(s.present[0])])
    window.transparent.setChecked(True)
    settle(qapp, 120)
    img = plot.img.image.reshape(-1, 4)
    grey = (img[:, 0] == 225) & (img[:, 1] == 225) & (img[:, 2] == 225)
    assert grey.any()                                    # other clusters, drawn in plain grey


# ---- scale of the cluster sizes
def test_scaled_heights():
    c = np.array([0, 1, 100, 10_000])
    assert np.allclose(scaled(c, "sqrt"), [0, 1, 10, 100])
    assert np.allclose(scaled(c, "log10"), [0, 0, 2, 4])
    assert np.allclose(scaled(c, "linear"), c)


def test_ticks_give_numbers_of_cells():
    assert [t for _, t in count_ticks(25_000, "log10")] == ["1", "10", "100", "1,000", "10k"]
    sq = count_ticks(25_000, "sqrt")
    assert sq[0] == (0.0, "0") and ("20k" in [t for _, t in sq])
    assert all(y == pytest.approx(np.sqrt(float(t.replace("k", "000").replace(",", "")))) for y, t in sq)
    lin = count_ticks(25_000, "linear")
    gaps = np.diff([y for y, _ in lin])
    assert (gaps >= 25_000 / 6 - 1e-9).all()


def test_sizes_default_to_square_root_and_switch(window, qapp):
    sz, s = window.sizes, window.s
    assert DEFAULT_SCALE == "sqrt" and sz.scale == "sqrt" and sz.scale_actions["sqrt"].isChecked()
    rows = s.rows()
    assert np.allclose(sz.heights, np.sqrt(s.counts[rows]))
    assert "square root" in sz.pw.getAxis("left").labelText
    sz.scale_actions["log10"].setChecked(True)
    assert sz.scale == "log10" and np.allclose(sz.heights, np.log10(np.maximum(s.counts[rows], 1)))
    sz.scale_actions["linear"].setChecked(True)
    assert sz.scale == "linear" and np.allclose(sz.heights, s.counts[rows])
    assert sz.pw.getAxis("left").labelText == "cells"


@pytest.mark.parametrize("scale", ["sqrt", "log10", "linear"])
def test_in_cell_mode_the_coloured_part_is_the_selected_fraction(window, qapp, scale):
    s, sz = window.s, window.sizes
    sz.set_scale(scale)
    cells = s.cells_of([int(s.present[0])])
    s.select_cells(cells[: len(cells) // 2], how="replace")
    settle(qapp)
    i = list(s.rows()).index(int(s.present[0]))
    keep = np.flatnonzero(sz.fraction > 0)
    j = list(keep).index(i)
    assert sz.part.opts["height"][j] == pytest.approx(sz.heights[i] * sz.fraction[i])
    assert sz.fraction[i] == pytest.approx(0.5, abs=0.01)


# ---- drawing order
def test_reshuffle_draws_another_order_and_keeps_the_rest(s):
    codes, order = s.codes.copy(), s.order.copy()
    s.select_clusters([int(s.present[0])])
    sel, version = set(s.clusters), s.sel_version
    seen = []
    s.subscribe(seen.append)
    assert s.reshuffle() == 1
    assert seen == [ORDER]
    assert not np.array_equal(s.order, order) and np.array_equal(np.sort(s.order), np.arange(s.inputs.n))
    assert np.array_equal(s.rank[s.order], np.arange(s.inputs.n))
    assert np.array_equal(s.ocodes, s.codes[s.order])
    assert np.array_equal(s.codes, codes) and s.clusters == sel and s.sel_version == version
    assert not s.undo_stack


def test_a_shuffle_is_reproducible(inputs_dir):
    a, b = Session(read_inputs(inputs_dir)), Session(read_inputs(inputs_dir))
    a.reshuffle()
    a.reshuffle()
    b.reshuffle()
    b.reshuffle()
    assert np.array_equal(a.order, b.order)


def test_reshuffle_follows_an_edit(s):
    s.select_clusters([int(s.present[0]), int(s.present[1])])
    s.merge()
    s.reshuffle()
    assert np.array_equal(s.ocodes, s.codes[s.order])
    s.undo()
    assert np.array_equal(s.ocodes, s.codes[s.order])


def test_the_menu_item_shuffles_the_views(window, qapp):
    s, plot = window.s, window.plots[0]
    follower = window.plots[4]
    result = s.result()
    settle(qapp, 300)
    image = drawn(plot, None)
    view = plot.vb.viewRange()
    fitted = window.pca.fitted
    contour = follower.contour_cells().copy()
    window.shuffle_action.trigger()
    settle(qapp, 200)
    assert "shuffle 1" in window.statusBar().currentMessage()
    assert not np.array_equal(drawn(plot, None), image)       # other cells on top where clusters overlap
    assert plot.vb.viewRange() == view
    assert window.pca.fitted is not fitted
    assert not np.array_equal(follower.contour_cells(), contour)
    assert s.result() == result


def test_a_shuffle_does_not_change_a_blended_image(window, qapp):
    plot = window.plots[0]
    settle(qapp, 300)
    image = drawn(plot, 0.2)
    window.s.reshuffle()
    assert np.array_equal(drawn(plot, 0.2), image)

import numpy as np
import pytest

from cluster_refine import read_inputs
from cluster_refine.model.compare import compare, iqr_marker, marker_order, spread
from cluster_refine.model.pca import Fit, align, balanced, cap_for, fit, project, top_markers
from cluster_refine.model.session import SELECTION, SPREAD, Session
from cluster_refine.model.stats import NB, Stats, bin_markers

NAN = np.nan
# codes 0..3 (0 unassigned, never compared), 3 markers
MEDIAN = np.array([[NAN] * 3, [1, 2, 3], [3, 2, 1], [2, 6, 2]], float)
SPREADS = np.array([[NAN] * 3, [0.5, 1, 2], [1, 1, 1], [2, 0.5, 4]], float)
REF_SPREAD = np.array([1, 0.5, 2], float)
FLAGGED = np.array([False, True, False])
ALL = np.array([1, 1, 1], float)


def test_spread_is_floored_and_empty_stays_empty():
    got = spread(np.array([1.0, 1.0, NAN]), np.array([1.2, 3.0, NAN]), 0.5)
    np.testing.assert_allclose(got[:2], [0.5, 2.0])
    assert np.isnan(got[2])
    np.testing.assert_allclose(spread(np.array([1.0]), np.array([1.2]), 0), [0.2])


def test_iqr_marker_is_the_median_of_the_floored_spreads():
    raw = np.array([[NAN, NAN], [0.2, 1.0], [0.4, 3.0], [0.3, 2.0]])
    ref, flagged = iqr_marker(raw, np.array([1, 2, 3]), 0.5)
    np.testing.assert_allclose(ref, [0.5, 2.0])        # [0.5, 0.5, 0.5] and [1, 3, 2]
    assert flagged.tolist() == [True, False]            # median of 0.2, 0.4, 0.3 is below the floor
    ref, flagged = iqr_marker(raw, np.array([], int), 0.5)
    np.testing.assert_allclose(ref, [0.5, 0.5])
    assert not flagged.any()


def test_compare_two_clusters_with_their_mean():
    c = compare(MEDIAN, SPREADS, REF_SPREAD, FLAGGED, [1, 2], [0, 1, 2], ALL)
    assert c.reference_name == "mean of the clusters"
    np.testing.assert_allclose(c.reference, [2, 2, 2])
    np.testing.assert_allclose(c.diff, [[-1, 0, 1], [1, 0, -1]])
    np.testing.assert_allclose(c.scaled, [[-1, 0, 0.5], [1, 0, -0.5]])
    np.testing.assert_allclose(c.ratio, [[0.5, 2, 1], [1, 2, 0.5]])
    assert c.flagged.tolist() == [False, True, False]
    assert marker_order(c.scaled).tolist() == [0, 2, 1]


def test_compare_one_cluster_with_all_cells_on_some_markers():
    c = compare(MEDIAN, SPREADS, REF_SPREAD, FLAGGED, [3], [2, 1], ALL)
    assert c.reference_name == "all cells"
    np.testing.assert_allclose(c.diff, [[1, 5]])
    np.testing.assert_allclose(c.scaled, [[0.5, 10]])
    np.testing.assert_allclose(c.ratio, [[2, 1]])
    assert marker_order(c.scaled).tolist() == [1, 0]


def test_quantiles_of_all_the_cells():
    rng = np.random.default_rng(3)
    x = rng.normal(2, 1, (3, 4000)).astype(np.float32)
    codes = rng.integers(0, 5, 4000)
    lo, hi = np.full(3, -3.0), np.full(3, 7.0)
    st = Stats(bin_markers(x, lo, hi), codes, lo, hi)
    got = st.overall([0.1, 0.5, 0.9])
    want = np.quantile(x, [0.1, 0.5, 0.9], axis=1)
    assert np.abs(got - want).max() < (hi[0] - lo[0]) / NB


def test_session_spread_and_comparison(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    seen = []
    s.subscribe(seen.append)
    assert s.spread_name == "q25-q75" and s.floor == 0.5
    assert (s.iqr_marker >= 0.5).all() and np.isnan(s.spread[0]).all() == (s.counts[0] == 0)
    ref = s.iqr_marker.copy()
    assert s.comparison() is None
    s.select_clusters([0, 2, 3])                         # unassigned never compared
    c = s.comparison()
    assert c.clusters.tolist() == [2, 3] and c.markers.tolist() == s.markers_on
    np.testing.assert_allclose(c.reference, s.median[[2, 3]].mean(axis=0))
    np.testing.assert_array_equal(s.iqr_marker, ref)    # never from the selection
    s.select_clusters([2])
    assert s.comparison(markers=[1]).reference_name == "all cells"
    s.set_spread("q10-q90")
    assert (s.iqr_marker >= ref).all() and (s.iqr_marker > ref).any() and seen[-1] == SPREAD
    s.set_spread(floor=100)
    np.testing.assert_allclose(s.iqr_marker, 100)
    assert s.flagged.all()
    n = len(seen)
    s.set_spread("q10-q90", 100)                         # no change, no notification
    assert len(seen) == n and seen[:2] == [SELECTION, SELECTION]
    with pytest.raises(ValueError):
        s.set_spread("q5-q95")
    with pytest.raises(ValueError):
        s.set_spread(floor=-1)
    assert s.result()["settings"]["spread"] == "q10-q90" and s.result()["settings"]["spread_floor"] == 100


def test_cells_of_clusters_follow_the_drawing_order(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    cells = s.cells_of([1, 4])
    assert set(cells.tolist()) == set(np.flatnonzero(np.isin(s.codes, [1, 4])).tolist())
    rank = np.empty_like(s.order)
    rank[s.order] = np.arange(len(s.order))
    assert (np.diff(rank[cells]) > 0).all()


def test_balanced_sample_takes_the_first_cells_of_each_cluster():
    codes = np.array([1, 1, 2, 1, 2, 3, 1])
    assert balanced(codes, 2).tolist() == [0, 1, 2, 4, 5]
    assert balanced(codes, 10).tolist() == list(range(7))
    assert balanced(np.array([], int), 2).tolist() == []
    assert cap_for(99) == 1010 and cap_for(4) == 5000 and cap_for(0) == 5000


def test_pca_of_cells_on_a_line():
    t = np.array([-2, -1, 0, 1, 2], np.float32)
    x = np.vstack([t, 2 * t + 1, np.zeros(5, np.float32)])     # marker 1 has twice the spread of marker 0
    cells = np.arange(5)
    f = fit(x, cells, [0, 1], np.array([1.0, 2.0, 1.0]))
    np.testing.assert_allclose(f.center, [0, 1])
    np.testing.assert_allclose(np.abs(f.axes[:, 0]), [2 ** -0.5] * 2, atol=1e-9)   # after scaling: the line y = x
    assert f.axes[:, 0].min() > 0                                                     # largest loading positive
    np.testing.assert_allclose(f.variance, [1, 0], atol=1e-9)
    px, py = project(x, cells, f)
    np.testing.assert_allclose(px, t * 2 ** 0.5, atol=1e-6)    # (t, t) projected on the unit diagonal
    np.testing.assert_allclose(py, 0, atol=1e-6)
    np.testing.assert_allclose(f.loadings(3)[2], [0, 0])
    assert fit(x, cells, [], np.ones(3)) is None and fit(x, cells[:1], [0], np.ones(3)) is None


def test_projection_of_few_or_many_cells_agree():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (4, 800)).astype(np.float32)
    f = fit(x, np.arange(800), [0, 2, 3], np.array([1.0, 1.0, 2.0, 0.5]))
    many = rng.permutation(800)                  # matrix product
    few = many[:50]                              # marker by marker
    px, py = project(x, many, f)
    qx, qy = project(x, few, f)
    np.testing.assert_allclose(px[:50], qx, atol=1e-5)
    np.testing.assert_allclose(py[:50], qy, atol=1e-5)
    xs = (x[[0, 2, 3]][:, many].T - f.center) / f.scale @ f.axes
    np.testing.assert_allclose(np.c_[px, py], xs, atol=1e-5)


def test_top_markers_of_each_axis():
    f = Fit(markers=np.array([3, 5, 8, 9]), center=np.zeros(4), scale=np.ones(4),
            axes=np.array([[0.1, 0.7], [-0.8, 0.1], [0.5, -0.6], [0.3, 0.2]]), variance=np.array([0.5, 0.3]), cells=10)
    assert top_markers(f) == [5, 8, 3]              # axis 1: 5, 8; axis 2: 3 (0.7), 8 already there
    assert top_markers(f, 1) == [5, 3]
    f.axes[:, 1] = 0                                # a single marker: no second axis
    assert top_markers(f) == [5, 8]


def test_a_new_fit_keeps_the_direction_of_the_previous_axes():
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 1, (3, 500)) * np.array([[3], [1], [0.2]])).astype(np.float32)
    cells = np.arange(500)
    first = fit(x, cells, [0, 1, 2], np.ones(3))
    flipped = fit(x, cells, [0, 1, 2], np.ones(3))
    flipped.axes *= -1
    again = fit(x, cells, [0, 1, 2], np.ones(3), previous=flipped)
    np.testing.assert_allclose(again.axes, flipped.axes)
    align(again, first, 3)
    np.testing.assert_allclose(again.axes, first.axes)
    # a fit on other markers is aligned on the markers they share
    sub = fit(x, cells, [0, 1], np.ones(3), previous=flipped)
    assert sub.loadings(3)[:, 0] @ flipped.loadings(3)[:, 0] > 0

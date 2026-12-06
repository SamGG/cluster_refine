import numpy as np
import pytest

from cluster_refine import read_inputs
from cluster_refine.model.raster import dilate, in_polygon, raster
from cluster_refine.model.session import CLUSTERING, MARKERS, SELECTION, Session
from cluster_refine.model.stats import NB, Stats, bin_markers


@pytest.fixture
def small():
    rng = np.random.default_rng(0)
    x = rng.normal(3, 1, (4, 5000)).astype(np.float32)
    codes = rng.integers(0, 6, 5000).astype(np.int16)
    lo, hi = np.full(4, -2, np.float32), np.full(4, 8, np.float32)
    return x, codes, lo, hi


def test_medians_from_histograms_are_within_a_level(small):
    x, codes, lo, hi = small
    st = Stats(bin_markers(x, lo, hi), codes, lo, hi)
    q = st.quantiles([0.25, 0.5, 0.75])
    width = (hi[0] - lo[0]) / NB
    for c in range(6):
        for j, f in enumerate((0.25, 0.5, 0.75)):
            exact = np.quantile(x[:, codes == c], f, axis=1)
            assert np.abs(q[j, c] - exact).max() < width
    assert np.isnan(q[1, 6]).all()                                  # no cell with code 6
    np.testing.assert_array_equal(st.counts()[:6], np.bincount(codes, minlength=6))


def test_values_beyond_the_limits_go_to_the_edge_levels():
    b = bin_markers(np.array([[-5, 0, 0.5, 1, 9]], np.float32), np.array([0.0]), np.array([1.0]))
    assert b.tolist() == [[0, 0, NB // 2, NB - 1, NB - 1]]


@pytest.mark.parametrize("which", ["few", "many", "new rows"])
def test_an_update_equals_a_full_computation(small, which):
    x, codes, lo, hi = small
    bins = bin_markers(x, lo, hi)
    st = Stats(bins, codes, lo, hi, headroom=4)
    codes = codes.copy()
    idx = {"few": np.flatnonzero(codes == 2), "many": np.flatnonzero(codes > 0),
           "new rows": np.flatnonzero(codes == 3)[:10]}[which]
    old = codes[idx].copy()
    codes[idx] = {"few": 1, "many": 5, "new rows": 40}[which]
    st.change(idx, old, codes)
    full = Stats(bins, codes, lo, hi, headroom=4)
    rows = min(st.rows, full.rows)
    np.testing.assert_array_equal(st.H[:, :rows], full.H[:, :rows])
    assert st.H[:, rows:].sum() == 0 and full.H[:, rows:].sum() == 0


def test_raster_last_cell_wins_and_outside_is_empty():
    xs = np.array([0.5, 0.5, 3.5, 9.0, np.nan], np.float32)
    ys = np.array([0.5, 0.5, 1.5, 0.5, 0.5], np.float32)
    owner, pix = raster(xs, ys, (0, 0, 4, 2), 4, 2)
    assert owner.reshape(2, 4).tolist() == [[1, -1, -1, -1], [-1, -1, -1, 2]]
    assert pix.tolist() == [0, 0, 7]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_polygon_gate_by_grid_equals_the_exact_test(seed):
    rng = np.random.default_rng(seed)
    xs, ys = rng.normal(0, 1, (2, 200_000)).astype(np.float32)
    a = np.sort(rng.uniform(0, 2 * np.pi, 10))
    r = rng.uniform(0.3, 2.5, 10)                       # a random concave 10-vertex polygon
    poly = list(zip(r * np.cos(a), r * np.sin(a)))
    fast = in_polygon(xs, ys, poly, exact_below=0)
    exact = in_polygon(xs, ys, poly, exact_below=10 ** 9)
    assert len(exact) > 1000
    np.testing.assert_array_equal(fast, exact)
    # points exactly on the borders of grid cells and on vertices
    gx = np.repeat(np.linspace(-2.5, 2.5, 513), 513).astype(np.float32)
    gy = np.tile(np.linspace(-2.5, 2.5, 513), 513).astype(np.float32)
    np.testing.assert_array_equal(in_polygon(gx, gy, poly, exact_below=0), in_polygon(gx, gy, poly, exact_below=10 ** 9))


def test_dilate_makes_squares_and_the_last_cell_wins():
    owner = np.full((5, 6), -1)
    owner[1, 1], owner[2, 2], owner[4, 5] = 7, 3, 0
    got = dilate(owner)
    assert got.tolist() == [
        [7, 7, 7, -1, -1, -1],
        [7, 7, 7, 3, -1, -1],
        [7, 7, 7, 3, -1, -1],
        [-1, 3, 3, 3, 0, 0],
        [-1, -1, -1, -1, 0, 0]]
    assert owner[0, 0] == -1                       # the input is not changed
    np.testing.assert_array_equal(dilate(np.zeros((1, 1))), [[0]])


def test_polygon_gate_against_geometry():
    g = np.linspace(-1.95, 1.95, 40, dtype=np.float32)
    xs, ys = (a.ravel() for a in np.meshgrid(g, g))
    square = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    inside = in_polygon(xs, ys, square)
    np.testing.assert_array_equal(np.sort(inside), np.flatnonzero((abs(xs) < 1) & (abs(ys) < 1)))
    # concave: an L shape
    ell = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    got = set(in_polygon(xs, ys, ell).tolist())
    want = {i for i in range(len(xs)) if 0 < xs[i] < 2 and 0 < ys[i] < 2 and not (xs[i] > 1 and ys[i] > 1)}
    assert got == want
    assert len(in_polygon(xs, ys, [(0, 0), (1, 1)])) == 0


def test_session_selection_markers_and_clustering(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    seen = []
    s.subscribe(seen.append)
    assert s.clustering.name == "reference" and 0 not in s.present
    assert s.median.shape[1] == 6 and set(s.present) == set(np.unique(s.codes)) - {0}
    np.testing.assert_array_equal(s.ocodes, s.codes[s.order])
    s.select_clusters([1, 2])
    s.select_clusters([2, 3], add=True)
    assert s.clusters == {1, 3}
    s.set_markers([4, 0, 0])
    assert s.markers_on == [0, 4]
    with pytest.raises(IndexError):
        s.set_markers([9])
    s.set_clustering("computed")
    assert s.clusters == set() and s.clustering.name == "computed" and s.codes.max() > 8
    assert seen == [SELECTION, SELECTION, MARKERS, CLUSTERING]


def test_session_result_keeps_the_source_untouched(inputs_dir):
    inp = read_inputs(inputs_dir)
    s = Session(inp)
    s.codes[:10] = 0                      # an edit changes the working copy only
    assert inp.clustering("reference").codes[:10].min() > 0
    r = s.result()
    assert r["source"] == "reference" and r["codes"] is s.codes and r["labels"][1] == "pop 1"
    assert r["settings"]["markers"] == inp.names

import itertools

import numpy as np
import pytest

from cluster_refine import read_autosave, read_inputs, remove_autosave
from cluster_refine.io import digest, write_autosave
from cluster_refine.model.confusion import assignment, confusion
from cluster_refine.model.session import CLUSTERING, SELECTION, UNDO_LIMIT, Session
from cluster_refine.model.stats import Stats


def same_stats(s: Session) -> None:
    """The statistics kept up to date by the edits equal a full computation."""
    full = Stats(s.bins, s.codes, s.inputs.lo, s.inputs.hi)
    rows = min(s.stats.rows, full.rows)
    np.testing.assert_array_equal(s.stats.H[:, :rows], full.H[:, :rows])
    assert s.stats.H[:, rows:].sum() == 0 and full.H[:, rows:].sum() == 0
    np.testing.assert_array_equal(s.ocodes, s.codes[s.order])
    np.testing.assert_array_equal(s.counts[:len(np.bincount(s.codes))], np.bincount(s.codes))


@pytest.fixture
def s(inputs_dir):
    return Session(read_inputs(inputs_dir))


# ---- edits
def test_merge_keeps_the_smallest_code_and_its_label(s):
    seen = []
    s.subscribe(seen.append)
    source = s.clustering.codes.copy()
    n3, n5 = s.counts[3], s.counts[5]
    iqr = s.iqr_marker.copy()
    s.select_clusters([5, 3])
    assert s.can_merge() and not s.can_undo()
    assert s.merge() == 3
    assert s.counts[3] == n3 + n5 and s.counts[5] == 0 and 5 not in s.present
    assert s.labels[3] == "pop 3" and 5 not in s.labels
    assert s.clusters == {3} and s.history == ["merged clusters 3, 5 into 3"]
    assert seen[-2:] == [CLUSTERING, SELECTION]
    np.testing.assert_array_equal(s.clustering.codes, source)       # the source is never changed
    np.testing.assert_array_equal(s.iqr_marker, iqr)                 # IQR_marker comes from the source
    same_stats(s)
    s.select_clusters([3])
    assert not s.can_merge()
    with pytest.raises(ValueError):
        s.merge()


def test_merge_into_an_unlabelled_cluster_takes_a_label(s):
    s.labels.pop(2)
    s.select_clusters([2, 6])
    s.merge()
    assert s.labels[2] == "pop 6" and 6 not in s.labels


def test_new_cluster_from_cells_never_reuses_a_code(s):
    top = int(s.codes.max())
    cells = np.flatnonzero(np.isin(s.codes, [1, 4]))[::3]
    s.select_cells(cells)
    code = s.new_cluster()
    assert code == top + 1 and s.counts[code] == len(cells) and s.clusters == {code} and s.mode == "clusters"
    assert s.history[-1] == f"new cluster {code}: {len(cells):,} cells from clusters 1, 4"
    same_stats(s)
    s.undo()
    assert s.counts[code] == 0 and code not in s.present
    s.select_clusters([2])
    assert s.new_cluster() == top + 2                       # not top + 1 again, even after the undo
    assert s.counts[2] == 0
    same_stats(s)


def test_unassign_cells_and_clusters(s):
    s.select_cells(np.flatnonzero(s.codes == 7)[:10])
    assert s.unassign() == 10 and s.selection_mask() is None and "pop 7" == s.labels[7]
    s.select_clusters([8])
    n = int(s.counts[8])
    assert s.unassign() == n and 8 not in s.labels and 8 not in s.present
    assert s.counts[0] == n + 10 + int((s.clustering.codes == 0).sum())
    same_stats(s)
    s.select_cells(np.flatnonzero(s.codes == 0))            # already unassigned: no edit recorded
    assert s.unassign() == 0 and len(s.history) == 2


def test_undo_restores_codes_labels_and_statistics(s):
    states = [(s.codes.copy(), dict(s.labels))]
    s.select_clusters([1, 2])
    s.merge()
    states.append((s.codes.copy(), dict(s.labels)))
    s.select_cells(np.arange(0, 3000, 7))
    s.new_cluster()
    states.append((s.codes.copy(), dict(s.labels)))
    s.select_clusters([3])
    s.unassign()
    for codes, labels in reversed(states):
        s.undo()
        np.testing.assert_array_equal(s.codes, codes)
        assert s.labels == labels
        same_stats(s)
    assert not s.can_undo() and s.history == [] and not s.edited
    with pytest.raises(ValueError):
        s.undo()


def test_undo_keeps_the_last_edits_only(s):
    for i in range(UNDO_LIMIT + 3):
        s.select_cells([i], "replace")
        s.new_cluster()
    assert len(s.history) == UNDO_LIMIT + 3 and len(s.undo_stack) == UNDO_LIMIT
    while s.can_undo():
        s.undo()
    assert len(s.history) == 3                    # the oldest edits stay, they can no longer be undone


def test_another_clustering_drops_the_edits(s):
    s.select_clusters([1, 2])
    s.merge()
    s.set_clustering("computed")
    assert not s.edited and not s.can_undo() and s.next_code == int(s.codes.max()) + 1
    np.testing.assert_array_equal(s.codes, s.inputs.clustering("computed").codes)


def test_result_carries_the_edits(s):
    s.select_clusters([1, 2])
    s.merge()
    r = s.result()
    assert r["history"] == ["merged clusters 1, 2 into 1"] and 2 not in r["labels"] and r["labels"][1] == "pop 1"
    assert r["source"] == "reference" and r["codes"] is s.codes


def test_spread_change_keeps_iqr_marker_from_the_source(s, inputs_dir):
    s.select_clusters(list(s.present[:4]))
    s.merge()
    s.set_spread("q10-q90")
    fresh = Session(read_inputs(inputs_dir), spread="q10-q90")
    np.testing.assert_allclose(s.iqr_marker, fresh.iqr_marker)


# ---- autosave
def test_autosave_round_trip_and_resume(s, inputs_dir, tmp_path):
    s.select_clusters([1, 2])
    s.merge()
    s.select_cells(np.arange(50))
    code = s.new_cluster()
    write_autosave(tmp_path / "auto", **s.autosave_args())
    doc = read_autosave(tmp_path / "auto")
    assert doc["history"] == s.history and doc["source"] == "reference" and doc["next_code"] == code + 1

    t = Session(read_inputs(inputs_dir))
    assert t.can_resume(doc)
    seen = []
    t.subscribe(seen.append)
    t.resume(doc)
    np.testing.assert_array_equal(t.codes, s.codes)
    assert t.labels == s.labels and t.history == s.history and not t.can_undo() and seen == [CLUSTERING]
    np.testing.assert_allclose(t.iqr_marker, s.iqr_marker)
    same_stats(t)
    t.select_cells([60])
    assert t.new_cluster() == code + 1

    # another source, other cells, a damaged file: not resumable
    assert not t.can_resume({**doc, "source_digest": digest(s.codes)})
    assert not t.can_resume({**doc, "source": "gone"})
    assert not t.can_resume({**doc, "markers": doc["markers"][::-1]})
    (tmp_path / "auto" / "autosave.i16").write_bytes(b"\0" * 10)
    assert read_autosave(tmp_path / "auto") is None
    remove_autosave(tmp_path / "auto")
    remove_autosave(tmp_path / "auto")                     # nothing left: no error
    assert read_autosave(tmp_path / "auto") is None and read_autosave(tmp_path / "none") is None


# ---- confusion matrix
@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (6, 2), (5, 5)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_assignment_is_the_best_matching(shape, seed):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 50, shape) * (rng.random(shape) < 0.7)
    rows, cols = assignment(w)
    assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols) and (w[rows, cols] > 0).all()
    r, c = shape
    best = 0
    for perm in itertools.permutations(range(max(r, c)), min(r, c)):
        pairs = zip(range(r), perm) if r <= c else zip(perm, range(c))
        best = max(best, sum(w[i, j] for i, j in pairs))
    assert w[rows, cols].sum() == best


def test_confusion_puts_matching_clusters_on_the_diagonal():
    a = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 0, 5])
    b = np.array([7, 7, 2, 4, 4, 2, 2, 2, 7, 4, 0])
    c = confusion(a, b)
    assert c.matched == 3
    assert c.rows.tolist() == [1, 2, 3, 5, 0] and c.cols.tolist() == [7, 4, 2, 0]   # unmatched, then unassigned
    np.testing.assert_array_equal(np.diag(c.counts)[:3], [2, 2, 3])
    assert c.counts.sum() == len(a)
    np.testing.assert_allclose(c.row_percent()[0], [200 / 3, 0, 100 / 3, 0])
    assert assignment(np.zeros((3, 2)))[0].size == 0

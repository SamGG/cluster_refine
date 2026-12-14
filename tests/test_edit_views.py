import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from cluster_refine import browse, read_autosave, read_inputs, read_result
from cluster_refine.model.session import Session
from cluster_refine.views.window import RefineWindow


def settle(qapp, ms: int = 60):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    for _ in range(3):
        qapp.processEvents()


@pytest.fixture
def window(qapp, inputs_dir, tmp_path):
    w = RefineWindow(Session(read_inputs(inputs_dir)), tmp_path / "result.json", tmp_path / "auto")
    w.resize(1600, 1000)
    w.show()
    settle(qapp)
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


def test_edit_buttons_and_menu_follow_the_selection(window, qapp):
    c, s, acts = window.control, window.s, window.edit_actions
    assert not any(b.isEnabled() for b in (c.merge_button, c.new_button, c.unassign_button, c.undo_button))
    assert not any(a.isEnabled() for a in acts.values())
    s.select_clusters([1])
    settle(qapp)
    assert c.new_button.isEnabled() and c.unassign_button.isEnabled() and not c.merge_button.isEnabled()
    s.select_clusters([2], add=True)
    settle(qapp)
    assert c.merge_button.isEnabled() and acts["merge"].isEnabled()
    c.merge_button.click()
    settle(qapp)
    assert s.clusters == {1} and c.history.count() == 1 and c.history.item(0).text() == s.history[0]
    assert c.undo_button.isEnabled() and acts["undo"].text() == f"&Undo {s.history[0]}"
    assert 2 not in window.heatmap.s.present and len(window.sizes.fraction or []) == 0
    acts["undo"].trigger()
    settle(qapp)
    assert c.history.count() == 0 and not c.undo_button.isEnabled() and s.counts[2] > 0
    s.select_cells(np.arange(40), "replace")
    settle(qapp)
    acts["new"].trigger()
    settle(qapp)
    assert s.counts[s.next_code - 1] == 40 and s.mode == "clusters"
    acts["unassign"].trigger()
    settle(qapp)
    assert s.counts[s.next_code - 1] == 0 and len(s.history) == 2


def test_another_clustering_asks_before_dropping_the_edits(window, qapp):
    c, s = window.control, window.s
    s.select_clusters([1, 2])
    s.merge()
    asked = []
    c.confirm = lambda text: asked.append(text) or False
    c.clustering.setCurrentText("computed")
    assert asked and s.clustering.name == "reference" and s.edited and c.clustering.currentText() == "reference"
    c.confirm = lambda text: True
    c.clustering.setCurrentText("computed")
    settle(qapp)
    assert s.clustering.name == "computed" and not s.edited
    assert window.confusion.reference.currentText() == "computed"


def test_confusion_matrix_view(window, qapp):
    v, s = window.confusion, window.s
    v.reference.setCurrentText("computed")
    settle(qapp)
    c = v.c
    assert c.matched > 0 and c.counts.sum() == s.inputs.n
    i = 0
    a, b = int(c.rows[i]), int(c.cols[i])
    v.select_square(i, i)
    want = np.flatnonzero((s.codes == a) & (s.inputs.clustering("computed").codes == b))
    assert s.mode == "cells" and set(np.flatnonzero(s.cell_mask)) == set(want)
    assert f"edited {a} x computed {b}: {len(want):,} cells" in v.describe(i, i)
    for mode in ("row", "col"):
        v.display.setCurrentIndex(v.display.findData(mode))
        settle(qapp)
        assert v.values().max() <= 100
    # an edit changes the matrix
    s.select_clusters([int(c.rows[0]), int(c.rows[1])])
    s.merge()
    settle(qapp)
    assert len(v.c.rows) == len(c.rows) - 1


def test_autosave_after_edits_and_removal_after_undo(window, qapp, tmp_path):
    s = window.s
    s.select_clusters([3, 4])
    s.merge()
    assert window.autosave_timer.isActive()
    window.save_autosave()
    doc = read_autosave(tmp_path / "auto")
    assert doc["history"] == s.history and np.array_equal(doc["codes"], s.codes)
    s.undo()
    window.save_autosave()
    assert read_autosave(tmp_path / "auto") is None


def test_apply_writes_history_and_autosave_folder(window, tmp_path):
    s = window.s
    s.select_clusters([1, 2])
    s.merge()
    window.control.apply_button.click()               # the pending autosave is written first
    doc = read_result(tmp_path / "result.json")
    assert doc["history"] == ["merged clusters 1, 2 into 1"]
    assert doc["settings"]["autosave"] == (tmp_path / "auto").as_posix()
    assert read_autosave(tmp_path / "auto")["history"] == doc["history"]


def _apply_when_open(check=None):
    def apply():
        for w in QApplication.topLevelWidgets():
            if isinstance(w, RefineWindow) and w.result is None and w.isVisible():
                if check:
                    check(w)
                w.finish("applied")
                return
        QTimer.singleShot(50, apply)
    QTimer.singleShot(50, apply)


def test_browse_resumes_an_autosave(qapp, inputs_dir, tmp_path):
    def edit(w):
        w.s.select_clusters([5, 6])
        w.s.merge()
    _apply_when_open(edit)
    first = browse(inputs_dir, tmp_path / "r1.json", tmp_path / "auto")
    assert first["history"] == ["merged clusters 5, 6 into 5"]

    seen = []
    _apply_when_open(lambda w: seen.append((list(w.s.history), w.control.history.count())))
    out = browse(inputs_dir, tmp_path / "r2.json", tmp_path / "auto", resume=True)
    assert seen == [(first["history"], 1)]
    np.testing.assert_array_equal(out["codes"], first["codes"])

    _apply_when_open()
    out = browse(inputs_dir, tmp_path / "r3.json", tmp_path / "auto", resume=False)
    assert out["history"] == [] and (out["codes"] == read_inputs(inputs_dir).clusterings[0].codes).all()
    assert read_autosave(tmp_path / "auto")["history"] == first["history"]     # declined: kept, not removed

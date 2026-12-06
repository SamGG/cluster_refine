"""Marker copy/paste, editing the last gate, plot limits, the plot that follows the PCA, full screen and
tooltips."""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication

from cluster_refine import read_inputs
from cluster_refine.model.pca import best_axes, fit
from cluster_refine.model.raster import in_polygon, limits
from cluster_refine.model.session import Session
from cluster_refine.views.window import RefineWindow

from test_edit_views import settle


@pytest.fixture
def window(qapp, inputs_dir, tmp_path):
    w = RefineWindow(Session(read_inputs(inputs_dir)), None, None)
    w.resize(1600, 1000)
    w.show()
    settle(qapp)
    yield w
    w.result = w.result or {"status": "cancelled"}
    w.close()


# ---- model
def test_limits_are_min_and_max_with_a_margin():
    assert limits(np.array([0.0, 10.0, np.nan, np.inf])) == pytest.approx((-0.5, 10.5))
    assert limits(np.array([2.0, 2.0])) == (1.5, 2.5)
    assert limits(np.array([np.nan])) == (0.0, 1.0)


def test_correlations_and_best_axes():
    rng = np.random.default_rng(1)
    n = 4000
    t = rng.normal(size=n)
    u = rng.normal(size=n)
    x = np.vstack([t * 5 + rng.normal(size=n) * 0.1,    # follows PC1 closely
                   t * 3 + rng.normal(size=n) * 2,      # follows PC1, noisy
                   u * 2 + rng.normal(size=n) * 0.1,    # follows PC2 closely
                   rng.normal(size=n) * 0.5]).astype(np.float32)
    f = fit(x, np.arange(n), [0, 1, 2, 3], np.ones(4))
    # the correlations computed from the fit equal those of the projected sample
    xs = (x - x.mean(1, keepdims=True)).astype(np.float64)
    scores = xs.T @ f.loadings(4)
    for j in range(4):
        for a in range(2):
            assert f.corr[j, a] == pytest.approx(np.corrcoef(x[j], scores[:, a])[0, 1], abs=1e-6)
    assert best_axes(f) == (0, 2)
    f.corr[:, 1] = f.corr[:, 0]               # the same marker would win both: Y takes the next one
    assert best_axes(f) == (0, 1)


def test_reselect_combines_with_the_selection_the_gate_found(inputs_dir):
    s = Session(read_inputs(inputs_dir))
    s.select_clusters([1])
    before = s.selection_mask().copy()
    s.select_cells(np.arange(10), how="add")
    token = s.gate_token()
    assert token is not None
    assert s.reselect_cells(token, np.arange(20, 30))
    expected = before.copy()
    expected[20:30] = True
    assert (s.cell_mask == expected).all()
    epoch = s.gate_epoch
    assert not s.reselect_cells(token, np.arange(5))         # the token of the first gate is spent
    new = s.gate_token()
    s.select_clusters([2])                                     # another selection: no more editing
    assert s.gate_token() is None and not s.reselect_cells(new, np.arange(5))
    assert epoch < s.gate_epoch


# ---- control panel
def test_copy_and_paste_markers(window, qapp):
    c, s = window.control, window.s
    names = s.inputs.names
    c.check_all(Qt.CheckState.Unchecked)
    c.markers.item(1).setCheckState(Qt.CheckState.Checked)
    c.markers.item(3).setCheckState(Qt.CheckState.Checked)
    c.copy_markers()
    assert QApplication.clipboard().text() == f"{names[1]}\t{names[3]}"
    c.paste_markers(f" {names[0]}\r\n{names[2]}\tnope\t{names[2]}\n")
    settle(qapp, 250)
    assert s.markers_on == [0, 2]
    assert "unknown: nope" in c.markers_note.text()
    c.paste_markers("nothing here")                            # no known name: nothing changes
    settle(qapp, 250)
    assert s.markers_on == [0, 2] and "No known marker" in c.markers_note.text()
    QApplication.clipboard().setText(names[4])
    c.paste_markers()
    settle(qapp, 250)
    assert s.markers_on == [4]


# ---- plots
def test_plot_limits_cover_all_the_cells(window):
    p = window.plots[0]
    (x0, x1), (y0, y1) = p.vb.viewRange()
    lo, hi = float(p.px.min()), float(p.px.max())
    assert x0 == pytest.approx(lo - 0.05 * (hi - lo), rel=1e-3, abs=1e-3)
    assert x1 == pytest.approx(hi + 0.05 * (hi - lo), rel=1e-3, abs=1e-3)


class Drag:
    """What CellPlot._drag reads of a pyqtgraph drag event."""

    def __init__(self, down, pos, start=False, finish=False, shift=False):
        self.down, self.pos, self.start, self.finish, self.shift = down, pos, start, finish, shift
        self.accepted = False

    def isStart(self):
        return self.start

    def isFinish(self):
        return self.finish

    def button(self):
        return Qt.MouseButton.LeftButton

    def buttonDownScenePos(self):
        return self.down

    def scenePos(self):
        return self.pos

    def modifiers(self):
        return Qt.KeyboardModifier.ShiftModifier if self.shift else Qt.KeyboardModifier.NoModifier

    def accept(self):
        self.accepted = True


def drag(p, start, end, shift=False):
    """Drag from start to end (view coordinates) in three events."""
    a, b = p.vb.mapViewToScene(QPointF(*start)), p.vb.mapViewToScene(QPointF(*end))
    mid = (a + b) / 2
    events = [Drag(a, mid, start=True, shift=shift), Drag(a, b, finish=True, shift=shift)]
    for ev in events:
        p._drag(ev)
    return all(ev.accepted for ev in events)


def box(p, f0, f1):
    """A square polygon over the fraction f0..f1 of the view."""
    (x0, x1), (y0, y1) = p.vb.viewRange()
    xa, xb = x0 + f0 * (x1 - x0), x0 + f1 * (x1 - x0)
    ya, yb = y0 + f0 * (y1 - y0), y0 + f1 * (y1 - y0)
    return [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]


def inside(p, poly):
    return np.sort(p.cells[in_polygon(p.px, p.py, poly)])


def test_the_last_gate_can_be_edited(window, qapp):
    s, p = window.s, window.plots[0]
    poly = box(p, 0.2, 0.5)
    p.apply_gate(poly)
    settle(qapp)
    assert p.editable() and p.handles.isVisible()
    # a vertex dragged: the selection follows the new polygon
    target = box(p, 0.2, 0.7)[2]
    assert drag(p, poly[2], target)
    settle(qapp)
    new = [poly[0], poly[1], target, poly[3]]
    assert np.allclose(p.gate_poly, new)
    assert (np.flatnonzero(s.cell_mask) == inside(p, new)).all()
    assert p.editable()
    # Shift+drag inside moves it all
    centre = (sum(x for x, _ in new) / 4, sum(y for _, y in new) / 4)
    (x0, x1), _ = p.vb.viewRange()
    dx = 0.1 * (x1 - x0)
    assert drag(p, centre, (centre[0] + dx, centre[1]), shift=True)
    settle(qapp)
    moved = [(x + dx, y) for x, y in new]
    assert np.allclose(p.gate_poly, moved, atol=1e-4 * (x1 - x0))
    assert (np.flatnonzero(s.cell_mask) == inside(p, p.gate_poly)).all()
    # a drag elsewhere, or inside without Shift, pans the view
    panned = []
    p._pan = lambda ev, axis=None: panned.append(ev)
    before = list(p.gate_poly)
    assert not drag(p, box(p, 0.9, 0.95)[0], box(p, 0.85, 0.95)[0])
    assert not drag(p, centre, (centre[0] + dx, centre[1]))
    assert len(panned) == 4 and p.gate_poly == before
    # another selection: the polygon goes
    s.select_clusters([1])
    settle(qapp)
    assert p.gate_poly is None and not p.handles.isVisible()


def test_a_gate_added_to_the_selection_is_edited_in_place(window, qapp):
    s, p, q = window.s, window.plots[0], window.plots[1]
    p.apply_gate(box(p, 0.1, 0.3))
    settle(qapp)
    first = s.cell_mask.copy()
    s.set_combine("add")
    q.apply_gate(box(q, 0.6, 0.8))
    settle(qapp)
    assert not p.editable() and q.editable() and p.gate_poly is not None
    q.move_gate(("vertex", 2), *box(q, 0.6, 0.95)[2])
    q.regate()
    settle(qapp)
    expected = first.copy()
    expected[inside(q, q.gate_poly)] = True
    assert (s.cell_mask == expected).all()
    assert p.gate_poly is not None                 # the first gate still holds


def test_plot_right_of_the_pca_follows_its_axes(window, qapp):
    p, pca = window.plots[4], window.pca
    settle(qapp, 200)
    names = window.s.inputs.names
    x, y = best_axes(pca.fitted)
    assert p.pca_axes.isChecked()
    assert (p.cx.currentText(), p.cy.currentText()) == (names[x], names[y])
    window.s.select_clusters([1, 2])
    settle(qapp, 200)
    x, y = best_axes(pca.fitted)
    assert (p.cx.currentText(), p.cy.currentText()) == (names[x], names[y])
    other = next(n for n in names if n not in (names[x], names[y]))
    p.cx.setCurrentText(other)                     # chosen by hand: no more following
    assert not p.pca_axes.isChecked()
    window.s.select_clusters([3])
    settle(qapp, 200)
    assert p.cx.currentText() == other
    p.pca_axes.setChecked(True)
    x, y = best_axes(pca.fitted)
    assert (p.cx.currentText(), p.cy.currentText()) == (names[x], names[y])


def test_f11_full_screen_and_back(window, qapp):
    assert window.full_screen.shortcut().toString() == "F11"
    assert window.full_screen in window.actions()            # works with the menu hidden
    window.full_screen.trigger()
    settle(qapp)
    assert window.menuBar().isHidden() and window.windowState() & Qt.WindowState.WindowFullScreen
    window.full_screen.trigger()
    settle(qapp)
    assert not window.menuBar().isHidden()
    assert not window.windowState() & Qt.WindowState.WindowFullScreen


def test_tooltips_can_be_hidden(window, qapp):
    w = window.control.merge_button
    ev = QHelpEvent(QEvent.Type.ToolTip, w.rect().center(), w.mapToGlobal(w.rect().center()))
    f = None
    window.show_tips.setChecked(False)
    f = window._tips_filter
    assert f is not None and f.eventFilter(w, ev)
    assert f.eventFilter(window.plots[0].pw, ev)
    assert not f.eventFilter(QApplication.instance(), ev)
    window.show_tips.setChecked(True)
    assert window._tips_filter is None

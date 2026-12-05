import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from cluster_refine import synthetic, write_inputs  # noqa: E402


@pytest.fixture
def arrays():
    return synthetic.make(n=3000, p=6, k=8, seed=1)


@pytest.fixture
def inputs_dir(tmp_path, arrays):
    return write_inputs(tmp_path / "in", **arrays)


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])

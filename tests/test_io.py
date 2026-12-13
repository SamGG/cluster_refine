import json

import numpy as np
import pytest

from cluster_refine import InputError, read_inputs, read_result, write_inputs, write_result
from cluster_refine.io import META


def test_round_trip(inputs_dir, arrays):
    inp = read_inputs(inputs_dir)
    assert inp.n == 3000 and inp.names == arrays["markers"]
    np.testing.assert_array_equal(inp.x, arrays["intensities"].T)
    assert [c.name for c in inp.clusterings] == ["reference", "computed"]
    np.testing.assert_array_equal(inp.clustering("reference").codes, arrays["clusterings"]["reference"])
    assert inp.clustering("reference").labels[3] == "pop 3" and inp.clustering("computed").labels == {}
    (e,) = inp.embeddings
    assert e.axes == ("umap 1", "umap 2")
    np.testing.assert_array_equal(e.xy, arrays["embeddings"]["umap"].T)
    assert inp.title == "synthetic 3000 cells"


def test_default_limits_cover_nearly_all_values(inputs_dir):
    inp = read_inputs(inputs_dir)
    inside = (inp.x >= inp.lo[:, None]) & (inp.x <= inp.hi[:, None])
    assert inside.mean() > 0.998


def test_given_limits_and_channels(tmp_path, arrays):
    d = write_inputs(tmp_path / "x", **arrays, limits={"M01": (-1, 7)}, channels={"M01": "Ch1"})
    m = read_inputs(d).markers[0]
    assert (m.lo, m.hi, m.channel) == (-1, 7, "Ch1")


def _meta(folder):
    return json.loads((folder / META).read_text(encoding="utf-8"))


def _set_meta(folder, meta):
    (folder / META).write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    (lambda m: m.update(format=2), "format"),
    (lambda m: m.update(n_cells=2999), "bytes"),
    (lambda m: m["clusterings"][0].update(file="../elsewhere.i16"), "plain file name"),
    (lambda m: m["clusterings"][0].update(file="nothing.i16"), "missing"),
    (lambda m: m.update(clusterings=[]), "at least one clustering"),
    (lambda m: m["markers"][1].update(name="M01"), "unique"),
    (lambda m: m["markers"][0].update(min=5, max=1), "below"),
    (lambda m: m.pop("markers"), "missing or invalid"),
])
def test_invalid_inputs(inputs_dir, change, message):
    meta = _meta(inputs_dir)
    change(meta)
    _set_meta(inputs_dir, meta)
    with pytest.raises(InputError, match=message):
        read_inputs(inputs_dir)


def test_missing_folder_and_negative_codes(tmp_path, inputs_dir):
    with pytest.raises(InputError, match="No meta.json"):
        read_inputs(tmp_path / "nothing")
    path = inputs_dir / _meta(inputs_dir)["clusterings"][0]["file"]
    codes = np.fromfile(path, "<i2")
    codes[5] = -1
    codes.tofile(path)
    with pytest.raises(InputError, match="0 \\(unassigned\\) or positive"):
        read_inputs(inputs_dir)


def test_writing_refuses_bad_arrays(tmp_path, arrays):
    x = arrays["intensities"].copy()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="M01"):
        write_inputs(tmp_path / "a", **{**arrays, "intensities": x})
    with pytest.raises(ValueError, match="codes"):
        write_inputs(tmp_path / "b", **{**arrays, "clusterings": {"c": np.full(3000, 40000)}})
    with pytest.raises(ValueError, match="one column per marker"):
        write_inputs(tmp_path / "c", **{**arrays, "markers": ["a"]})


def test_result_applied_and_cancelled(tmp_path):
    codes = np.array([0, 1, 2, 2, 7], np.int16)
    path = write_result(tmp_path / "result.json", "applied", codes=codes, source="ref", labels={2: "T"},
                        history=["merged 1+3"], settings={"markers": ["CD3"]})
    doc = read_result(path)
    assert doc["status"] == "applied" and doc["source"] == "ref" and doc["labels"] == {2: "T"}
    np.testing.assert_array_equal(doc["codes"], codes)
    assert doc["history"] == ["merged 1+3"] and doc["settings"] == {"markers": ["CD3"]}
    assert "colours" not in doc and "tree" not in doc                                      # optional
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.i16", "result.json"]   # no .tmp left
    tree = {"markers": ["CD3"], "scaling": "s", "edges": [{"from": 1, "to": 2, "length": 1.5}],
            "nodes": [{"code": 1, "n_cells": 1, "x": 0.0, "y": 1.0, "colour": "#ff0000"},
                      {"code": 2, "n_cells": 2, "x": 1.0, "y": 0.0, "colour": "#00ff00"}]}
    path = write_result(tmp_path / "r2.json", "applied", codes=codes, colours={0: "#969696", 1: "#ff0000"},
                        tree=tree)
    doc = read_result(path)
    assert doc["colours"] == {0: "#969696", 1: "#ff0000"} and doc["tree"] == tree

    path = write_result(tmp_path / "other.json", "cancelled")
    assert read_result(path) == {"format": 1, "status": "cancelled"}
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.json", "done")

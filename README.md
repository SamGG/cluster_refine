# cluster_refine

Browse a clustering of cytometry cells and refine it: views of the clusters (median heatmap, sizes, 2D plots
of markers or embeddings) linked by one selection, in a window whose views can be moved or detached.

It is an independent Python program: it needs only numpy, PySide6 (Essentials) and pyqtgraph, and works on
an input folder (see [FORMAT.md](FORMAT.md)) that any program can write. In cytoflow, the plugin
`flowbunch_refine_clusters` prepares that folder from a flowBunch and turns the result into a new clustering.

## Use

```bash
pip install .                                   # or: pip install -e ".[test]" to develop

python -m cluster_refine INPUT_DIR              # writes INPUT_DIR/result.json when the window closes
python -m cluster_refine INPUT_DIR --result out/result.json
python -m cluster_refine --demo demo_dir        # synthetic cells, to try it
```

From Python:

```python
import cluster_refine as cr

cr.write_inputs("in", intensities, markers, {"FlowSOM": codes},        # intensities: (cells, markers)
                labels={"FlowSOM": {1: "T cells"}}, embeddings={"UMAP": umap_xy})
result = cr.browse("in")                         # {"status": "applied", "codes": ..., ...} or {"status": "cancelled"}
```

`browse` works with or without a running Qt application.

## Window

- 3 x 4 views: minimum spanning tree, median heatmap, 2D plot, 2D plot (embedding) / parallel coordinates,
  differential medians, 2D plot (density), 2D plot / cluster sizes, confusion matrix, PCA, 2D plot.
- Every view is a dock: drag its title to move it, use its button to detach it. View > Reset layout.
- The control panel (clustering, selection, markers in use, Apply / Cancel) docks on the left or the right
  (its Panel menu, or the View menu).
- Click a cluster in any view to select it, Ctrl+click to add or remove one. In a 2D plot: drag to move,
  wheel to zoom, double-click for the whole view.

## Status

0.1.0 (milestone M1a): the views above that are not marked "not available yet", cluster selection, result.
Next: comparison heatmaps and PCA (M2), cell gates (M3), editing with undo (M4), tree and parallel
coordinates (M5).

## Development

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[test]"
.venv/Scripts/python -m pytest                   # Qt runs offscreen
```

Tests use synthetic cells only (`cluster_refine.synthetic`); real data never goes into the repository.

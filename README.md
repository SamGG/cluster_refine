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
  comparison of the selected clusters, 2D plot (density), 2D plot / cluster sizes, confusion matrix, PCA,
  2D plot.
- Every view is a dock: drag its title to move it, use its button to detach it. View > Reset layout.
- The control panel (clustering, spread, selection, how a gate combines, markers in use, Apply / Cancel) is on
  the right; it docks on the left or the right (its Panel menu, or the View menu).
- Two selection modes, shown in the control panel. Clusters: click a cluster in any view to select it,
  Ctrl+click to add or remove one. Cells: the Gate button of a 2D plot or of the PCA draws a polygon (click the
  vertices; double-click or click the first vertex to close; right-click to cancel). A gate replaces the
  selection, adds to it, removes from it or intersects it (the cells of selected clusters count). A polygon stays
  drawn while the selection it made holds. In a 2D plot: drag to move, wheel to zoom, double-click for the whole
  view.
- Cells are drawn in a random order fixed when the window opens, so overlaps are fair; with a selection, the
  other cells are drawn first in grey, the selected cells on top.
- In cell mode, the coloured part of each bar of the cluster sizes is the fraction of the cluster selected.
- The "..." menu of a 2D plot: Colour by cluster or by density, Enlarge dots (each cell drawn 3 times wider),
  Density gate threshold (on a density view, a gate keeps only the cells of the pixels at least that dense;
  lighter pixels are shown in grey). The PCA: Enlarge dots, Marker vectors (on by default), Markers... (its own
  markers).

## Statistics

- Median and spread of every cluster on every marker come from histograms of the markers cut into 1024 levels.
- Spread: q25-q75 (default) or q10-q90, raised to a floor (0.5 by default, on the transformed scale).
- IQR_marker: the median of the floored spreads of the clusters, per marker, computed when a clustering is
  chosen (never from the selection). A marker whose clusters mostly have a spread below the floor is marked *.
- Comparison of the selected clusters, four displays: (median - reference) / IQR_marker (default),
  median - reference, spread / IQR_marker, and the medians with the reference on top. The reference is the
  mean of the medians of the selected clusters, or all the cells when one cluster is selected. Markers can be
  sorted by their largest difference.
- PCA of the selected cells, or of the cells of the selected clusters (all clusters when none is selected).
  A gate drawn on it freezes it (axes and cells) while that gate holds; Following ends it. Fitted on a balanced
  sample
  (at most 5,000 cells per cluster, 100,000 in all), each marker divided by its IQR_marker; it follows the
  selection or is stopped (its axes stay), and uses the markers of the other views or its own.
  The 2 markers with the largest absolute loading on each axis are drawn as arrows from the centre (their
  loadings on the two axes; the longest arrow spans 40% of the cells); arrows that nearly meet share a label.

## Status

0.1.0 (milestone M1a): median heatmap, sizes, 2D plots, cluster selection, result.
M2: spread, comparison of the selected clusters, PCA. In progress (M3): cell mode, gates, density gate.
Next: editing with undo (M4), tree and parallel coordinates (M5).

## Development

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[test]"
.venv/Scripts/python -m pytest                   # Qt runs offscreen
```

Tests use synthetic cells only (`cluster_refine.synthetic`); real data never goes into the repository.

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
python -m cluster_refine INPUT_DIR --result out/result.json --autosave out/autosave
python -m cluster_refine --demo demo_dir        # synthetic cells, to try it
```

From Python:

```python
import cluster_refine as cr

cr.write_inputs("in", intensities, markers, {"FlowSOM": codes},        # intensities: (cells, markers)
                labels={"FlowSOM": {1: "T cells"}}, embeddings={"UMAP": umap_xy})
result = cr.browse("in")                         # {"status": "applied", "codes": ..., ...} or {"status": "cancelled"}
result = cr.browse("in", "out/result.json", autosave="out/autosave")   # also written there; edits autosaved
```

`browse` works with or without a running Qt application.

## Editing

- The clustering chosen in the control panel is copied; the edits change the copy, never the inputs. Choosing
  another clustering drops the edits (after a confirmation).
- Merge (Ctrl+M): the selected clusters go into the one with the smallest number, which keeps its colour and its
  label. New cluster (Ctrl+N): the selected cells, or the cells of the selected clusters, go into one new cluster,
  numbered after every code used so far (numbers are never reused). Unassign (Del): they get the code 0.
- Undo (Ctrl+Z): the last 20 edits; each keeps the cells it changed and their previous codes. The edits applied
  are listed in the control panel and returned as `history`.
- IQR_marker stays the one of the clustering copied while it is edited.
- Autosave (`--autosave DIR`, by default `INPUT_DIR/autosave`; `autosave=` of `browse`): the working copy is
  written one second after each edit. On the next start on the same cells and source clustering, the user is
  asked whether to resume it (resumed edits cannot be undone one by one). It is kept after Apply, and its folder
  is given in `settings.autosave` of the result, so the caller removes it once the result is used.
- Confusion matrix: the clusters being edited (rows) against another clustering (columns, by default the one
  copied), as % of the row (default), cells or % of the column. Matching clusters are on the diagonal (Hungarian
  assignment maximising the shared cells), then the unmatched clusters, then the unassigned cells. A click on a
  square selects the cells shared by the two clusters (Ctrl: adds them); a click left of a row selects its edited
  cluster, as a row of the median heatmap (Ctrl: adds or removes it).

## Window

- 3 x 4 views: minimum spanning tree, median heatmap, 2D plot, 2D plot (embedding) / parallel coordinates,
  comparison of the selected clusters, 2D plot (density), 2D plot / cluster sizes, confusion matrix, PCA,
  2D plot.
- Every view is a dock: drag its title to move it, use its button to detach it. View > Reset layout.
- The control panel (clustering, spread, selection, how a gate combines, markers in use, Apply / Cancel) is on
  the right; it docks on the left or the right (its Panel menu, or the View menu).
- Two selection modes, shown in the control panel. Clusters: click a cluster in any view to select it,
  Ctrl+click to add or remove one. Cells: the Gate button of a 2D plot or of the PCA draws a polygon (click the
  vertices; double-click or click the first vertex to close; right-click to cancel). A gate intersects the
  selection (default), replaces it, adds to it or removes from it (the cells of selected clusters count); with
  nothing selected, an intersecting gate selects its cells and ends the older polygons. A polygon stays
  drawn while the selection it made holds. The last gate, while the selection is still the one it made, shows its
  vertices as squares: drag a vertex, or Shift+drag inside the polygon to move it all; on release its cells are
  combined again, the same way, with the selection it found. In a 2D plot: drag to move, wheel to zoom,
  double-click for the whole view (from the smallest to the largest value, plus 5% of the range on each side).
- Colours: clusters next to each other on the minimum spanning tree get colours far apart (CIELAB), chosen when a
  clustering is copied; new clusters get a colour unlike their neighbours', the others keep theirs (View >
  Recolour the clusters: all anew, on the markers in use). View > Transparent cluster colours (off; opacity 0 to
  1 by 0.05, default 0.2): the cells of the 2D plots and of the PCA are transparent, the colours of the cells of
  a pixel are blended (their mean colour, opacity 1 - (1 - opacity)^n for n cells), whatever their order. The
  spanning tree, the cluster sizes and the parallel coordinates stay opaque.
- Order of the markers: drag a column of the median heatmap, an axis of the parallel coordinates or a marker of
  the control panel list; every view follows. Rows of the median heatmap and bars of the cluster sizes: by
  number, along the spanning tree (default) or by a hierarchical clustering (average linkage) of the medians.
  Columns of the median heatmap and axes of the parallel coordinates (heatmap "..." menu): the markers list
  (default), or a hierarchical clustering (average linkage) of the markers on the cluster medians, each divided by
  IQR_marker; the list does not change, and columns cannot be dragged then.
- Keys of the median heatmap, the parallel coordinates and the spanning tree (click the view first), in the
  order of the heatmap rows (cluster mode): with one cluster selected, up / down arrows select the previous / next
  cluster (they stop at the first and the last); Home / End select the first / last one.
- At the start: the UMAP (an embedding whose name holds "umap") in the first 2D plot (row 1, column 3), the tSNE
  (name holding "tsne", "t-sne" or "t_sne") in the second (column 4), enlarged dots, tooltips off
  (View > Show tooltips). View > Axis lists: markers in use first (on): the axis lists of the 2D plots hold the
  markers in use, the other markers, then the embedding axes. A 2D plot's menu: Swap the axes, Density width
  (cells counted in a square that wide around each pixel).
- Markers in the control panel: Copy puts the names of the markers in use on the clipboard, separated by tabs;
  Paste uses the markers named in the clipboard (separated by tabs or lines; unknown names are listed) and puts
  them at the top of the list: in the pasted order when all or none of the markers were checked, else in their
  current order.
- The 2D plot right of the PCA has the option "Axes from the PCA" (on): after each fit, X is the marker most
  correlated with PC1 and Y another one most correlated with PC2. Choosing an axis by hand turns it off. Its
  contour lines are on (the other 2D plots: off): lines around the densest regions holding 50, 80 and 95 % of the
  cells of a sample balanced across the clusters (25,000 cells, the default) or of the cells drawn in grey (all
  of them without a selection; menu "Contours of"), from a 200 x 200 grid smoothed by a Gaussian blur of 2 % of
  its side.
- F11 (View > Full screen): the window takes the whole screen, without its menu; F11 again restores it.
  View > Show tooltips: off hides the tooltips of the views and of the control panel.
- Cells are drawn in a random order fixed when the window opens, so overlaps are fair; with a selection, the
  other cells are drawn first in grey, the selected cells on top. View > Shuffle the drawing order of the cells
  (Ctrl+Shift+R) draws it again (seeds 1, 2, 3...): which cell shows where cells overlap (opaque colours), and the
  balanced samples of the PCA fit and of the contours; not an edit.
- Cluster sizes ("..." menu): square root (default), log10 or linear scale; the ticks give numbers of cells. In
  cell mode, the coloured part of each bar is the fraction of the cluster selected.
- Minimum spanning tree: one node per cluster (area: its size), joining the clusters with the closest medians on
  the markers in use, each divided by IQR_marker. Every edge has about the same length; nodes keep their place
  after an edit or a change of markers (its "..." menu: Lay out again, Cluster numbers). Click a node to select
  its cluster.
- Parallel coordinates and violins: the markers in use as vertical axes (common scale), never one line per cell.
  Layers (its "..." menu): cluster lines (medians; click a line to select its cluster), spread bands and violins
  (off by default) of the selected clusters (the first 8) and of the selected cells (black), and a grey background
  violin of all
  the cells or balanced (every cluster counts for at most 500 cells, the default). Box: drag along an axis to draw
  a box (one per marker); the boxes select the clusters whose median is inside every box (default), or the cells
  inside every box (combined as a gate is). Move or resize a box with its handles, right-click to remove it; the boxes
  stay while the selection is the one they made.
- The "..." menu of a 2D plot: Colour by cluster or by density, Enlarge dots (each cell drawn 3 times wider),
  Density gate threshold (on a density view, a gate keeps only the cells of the pixels at least that dense;
  lighter pixels are shown in grey). The PCA: Enlarge dots, Marker vectors (on by default), Markers... (its own
  markers).

## Statistics

- Median and spread of every cluster on every marker come from histograms of the markers cut into 1024 levels.
- Spread: q25-q75 (default), q10-q90 or q05-q95, raised to a floor (0.5 by default, on the transformed scale).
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
M2: spread, comparison of the selected clusters, PCA. M3: cell mode, gates, density gate.
M4: editing (merge, new cluster, unassign, undo), autosave and resume, confusion matrix.
M5: minimum spanning tree, parallel coordinates and violins with boxes.
0.2.0: M2-M5, then marker order, row orders, colours along the tree and view options.
0.3.0: the result carries the colour of each cluster and the minimum spanning tree (FORMAT.md).
0.4.0: paste orders the markers, clustered heatmap columns, arrow, Home and End keys, contour lines, rows of the confusion
matrix, new defaults (gate: intersect; confusion: % of the row; violins off).
0.5.0: transparent cluster colours (blended cells), scale of the cluster sizes, shuffle of the drawing order,
boxes select clusters by default, taller list of edits in the control panel.

## Development

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[test]"
.venv/Scripts/python -m pytest                   # Qt runs offscreen
```

Tests use synthetic cells only (`cluster_refine.synthetic`); real data never goes into the repository.

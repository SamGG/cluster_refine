# cluster_refine file formats (format 1)

All binary files are little-endian, without header. `n` is the number of cells, `p` the number of markers.
File names in `meta.json` are plain names of files in the input folder (no folder part).

## Input folder

| File | Content |
|---|---|
| `meta.json` | description, below |
| `intensities.f32` | float32, `p` blocks of `n` values: marker 1 for every cell, then marker 2, ... Values are on the transformed scale (the one to display); missing or infinite values are refused |
| one `.i16` file per clustering | int16, `n` codes in cell order; `0` = unassigned, `1`..`32767` = clusters |
| one `.f32` file per embedding | float32, `n` x values then `n` y values; `NaN` = cell without coordinates (not drawn) |

`meta.json` (UTF-8):

```json
{
  "format": 1,
  "title": "optional, shown in the window title",
  "n_cells": 2000000,
  "markers": [{"name": "CD3", "channel": "Nd142Di", "min": -0.5, "max": 7.2}],
  "intensities": "intensities.f32",
  "clusterings": [{"name": "FlowSOM", "file": "clustering_1.i16", "labels": {"1": "T cells"}}],
  "embeddings": [{"name": "UMAP", "file": "embedding_1.f32", "axes": ["UMAP 1", "UMAP 2"]}]
}
```

- `markers`: unique names; `min` < `max` are the limits of the plots and of the 1024 levels used for the
  statistics (values beyond them count in the first or last level). `channel` is optional.
- `clusterings`: at least one; unique names; `labels` maps codes (as strings) to names and is optional.
- `embeddings`: optional; `axes` defaults to `"<name> 1"`, `"<name> 2"`.

`cluster_refine.write_inputs()` writes such a folder from numpy arrays; `read_inputs()` reads and checks it.

## Result

Written at the path given by `--result` (default `<input folder>/result.json`), always atomically.

Cancelled (Cancel, or the window closed):

```json
{"format": 1, "status": "cancelled"}
```

Applied: the codes are written first, next to the JSON file with the extension `.i16` (int16, `n` codes,
same coding as the inputs), then the JSON file:

```json
{
  "format": 1, "status": "applied",
  "codes_file": "result.i16", "n_cells": 2000000,
  "source": "FlowSOM",
  "labels": {"1": "T cells"},
  "history": ["merged 3+7"],
  "settings": {"markers": ["CD3", "CD4"], "spread": "q25-q75", "spread_floor": 0.5}
}
```

- `source`: the clustering the codes started from.
- `history`: the edits, in order, as text for a report.
- `settings`: the choices of the session (markers in use, spread definition and its floor, ...); informative.
  With an autosave, `autosave` is its folder: the caller removes it once the result is used.

`cluster_refine.read_result()` reads it back, with the codes as an array.

## Autosave

A folder (given by `--autosave` or `browse(autosave=...)`) holding the working copy, rewritten after the edits:
`autosave.i16` (int16, `n` codes) first, then `autosave.json`, both atomically:

```json
{
  "format": 1, "saved_at": "2026-12-06T12:00:00Z", "n_cells": 2000000, "codes_file": "autosave.i16",
  "source": "FlowSOM", "source_digest": "<sha1 of the int16 codes of the source>",
  "markers": ["CD3", "CD4"], "labels": {"1": "T cells"}, "history": ["merged clusters 3, 7 into 3"],
  "next_code": 101
}
```

It is offered for resuming only to a session with the same number of cells, the same marker names and a source
clustering of that name with the same codes. `next_code` is the number of the next new cluster. It is removed
when all the edits are undone; `cluster_refine.read_autosave()` and `remove_autosave()` read and remove it.

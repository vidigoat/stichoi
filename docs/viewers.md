# Opening the pictures in other tools

```
stichoi export 20260701183151-w128-129.jpg --out exported --vc3d
```

writes, with the organisers' folders and names (our model name in place of theirs):

```
exported/PHercParis4/segments/20260701183151-w128-129/ink-detection/
    downsampled/PHercParis4-20260701183151-2.4um-0.22m-78keV-volume-20260411134726-stichoi-sharpened-ds8.jpg
    PHercParis4-20260701183151-2.4um-0.22m-78keV-volume-20260411134726-stichoi-sharpened-ds8.zarr
```

The Zarr is OME-Zarr 0.4 with axes y and x in micrometres and five levels. `--vc3d` also copies the JPEG into VC3D's cache. Without it nothing outside `--out` changes. A picture that does not have the size of the surface is refused.

## VC3D

1. Start VC3D once and close it, so that its cache folder is settled. Run `stichoi export ... --vc3d`. If VC3D uses another cache folder, add `--cache FOLDER`; the tool `vc_cache_root` prints it.
2. Start VC3D: **File > Open Data Catalog...**, sample **PHercParis4**, **Open Sample**.
3. Choose the 2.4 um volume `20260411134726`, then the surface, for example `w128-129`, in the surface list.
4. In the **Ink Detection** dock set **Detection** to `w128-129 - ink-detection-downsampled`. Set opacity and colormap there. No flip is needed.
5. To get the organisers' picture back: `stichoi export --vc3d-undo 20260701183151-w128-129`, then restart VC3D.

Careful: VC3D's label still names the organisers' picture while ours is shown. To compare the two, use the undo; they cannot stand side by side this way.

**What we checked.** `vc_reader`, the library with which VC3D reads its files, finds and opens our JPEG in the cache (villa commit 54e1f07, 25 December 2026). We did not start the VC3D window: the steps above come from its source code. The `stable` release of 3 November 2026 keeps pictures elsewhere, so `--vc3d` has no effect there.

## napari, neuroglancer, Python

- napari: `pip install napari-ome-zarr`, then `napari --plugin napari-ome-zarr FILE.zarr`. Without the plugin name napari may take its own reader, which leaves out the scale. The organisers' surface volume, opened the same way, has the same y and x in micrometres.
- neuroglancer: serve the folder over HTTP with CORS and add the source `zarr://http://localhost:PORT/....zarr`.
- PyPI `vesuvius` 0.2.4: `Volume(type="zarr", path="FILE.zarr")`, then `v[:, :]`, or `v[:, :, 1]` for the next level.
- `vesuvius` from the repository has no `Volume` any more; use `vc_reader`: `ZarrReader.open("FILE.zarr", level=0)`.

The Zarr was read back exactly with zarr 2.18.3, ome-zarr 0.11.1, tensorstore, napari-ome-zarr 0.6.1, `vesuvius` 0.2.4 and `vc_reader`. The neuroglancer page itself was not tried. VC3D cannot use the Zarr for its ink overlay.

## For everybody at once

If the organisers put the JPEG in the bucket and add this entry to the segment's `data` in `metadata.json`, VC3D lists it beside their own picture after **Refresh from Open Data**, with nothing to install:

    {"type": "ink-detection-sharpened",
     "origins": [{"path": "PHercParis4/segments/20260701183151-w128-129/ink-detection/downsampled/PHercParis4-20260701183151-2.4um-0.22m-78keV-volume-20260411134726-stichoi-sharpened-ds8.jpg",
                  "access_roots": [{"type": "s3", "url": "s3://vesuvius-challenge-open-data", "usage": "public-read"}]}],
     "parameters": {"target_volume": "20260411134726", "model_id": "stichoi-sharpened", "downscale": 8, "format": "jpg"}}

The type must contain `ink`, and neither `zarr` nor `3d`. It must be a JPEG: as soon as a segment has one JPEG, its other formats are not listed.

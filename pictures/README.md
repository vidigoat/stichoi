# The pictures: PHerc. Paris. 4, windings 10 to 129

Clearer ink pictures of the 28 surfaces of the 2026 unrolling that the Vesuvius Challenge published as `20260701...`. Together 1.7 square metres of papyrus.

## Download

The pictures are being finished and will be on the branch `pictures`.

`load.py` downloads what it needs by itself.

Each picture has exactly the size and grid of the organisers' ds8 picture of the same surface, so the two can be laid on each other. One pixel is 19.2 µm. Grey 0 means no papyrus, 36 no ink, 235 the strongest ink signal. The values are scores of models, not amounts of ink.

`index.csv` has one row for each surface: windings, size, papyrus area, checksum, the organisers' files it was made from, and whether each of our two ink models was taught on a part of these windings.

## What they are

The plain average of three pictures of the same 2.4 µm scan (volume 20260411134726):

1. the organisers' ink picture of the surface;
2. their 3D ink map v12A, drawn on the surface;
3. two small ink models of ours (D and E in [`readers/`](../readers/README.md)).

`stichoi sharpen` makes the same picture from the public files. No weights were tuned.

## What was tested, and what not

- **Known text.** On nine published columns of these surfaces (windings 10 to 45, 1,367 letters) our letter reader gets 59.4% of the letters right, 50.4% in the organisers' pictures.
- **Deep inside.** In 16 places at windings 46 to 123, 35.6% of the letters are confirmed by the organisers' 1.129 µm picture above chance, 28.5% in the organisers' 2.4 µm pictures. 13 of the 16 places were better, 3 were not. This is agreement between two scans, not truth, and the places were chosen where the 1.129 µm picture shows most letters.

[All tests](../docs/tests.md)


- **Where nothing was tested.** Windings 95 to 112 and 124 to 129 hold none of our test places. Neither of our models was taught there.
- **Where a model was taught.** On most surfaces of windings 46 to 94 and 113 to 123, one of the two models was taught on a window of the same windings, and on the surfaces with columns -6, -7, -8 and -12 both were (`index.csv`). There the pictures may look better than they are elsewhere. For the tests we used only models that had not been taught at the place.
- **New strokes are hints.** Compare with the organisers' picture before you rely on a stroke that only ours shows. No papyrologist has checked these pictures.
- **Faint seams.** Our models worked in tiles of 960 pixels. A thin straight line at a multiple of 960 pixels is not ink.
- **Not for other scrolls.** The recipe failed on PHerc. 139, 9B and 1667, and showed no clearer letters on PHerc. 814.

## Load them

```python
import load                                                    # needs numpy and opencv-python
name = load.surfaces()[0]
picture, hole = load.load(name, box=(5000, 3000, 1200, 900))   # x, y, width, height; values 0 to 1
xyz = load.to_xyz(name, 9000, 4000)                            # position in the 2.4 um scan, in voxels
px, py, um = load.to_pixel(name, *xyz)                         # and back, with the distance in micrometres
load.compare(name, (5000, 3000, 1200, 900), 'compare.png')     # the organisers' picture left, ours right
```

The same from the command line: `python load.py list`, `crop`, `compare`, `xyz`, `pixel`. Positions come from the organisers' mesh of the surface; only the parts needed are read from the public bucket. For VC3D, napari and neuroglancer see [docs/viewers.md](../docs/viewers.md).

## Licence and credit

CC BY-NC 4.0, like the data they are made from. Credit the [Vesuvius Challenge](https://scrollprize.org), whose scans, surfaces, ink picture and 3D ink map these pictures use, and say what you changed. Our part is the two small models, the drawing of the 3D map on the surfaces, and the averaging. Nobody at the challenge has checked or endorsed the pictures.

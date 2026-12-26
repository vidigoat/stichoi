# Before and after viewer

A static page that compares two registered pictures of each unrolled surface, before and after. It makes no
external requests and has no build step in the browser. It runs on GitHub Pages, on any web server, and from disk.

## Build

    pip install numpy opencv-python pillow
    python3 build.py --before BEFORE_DIR --after AFTER_DIR --site site.json --out site

Pictures are matched by name; endings such as `-2.4um`, `-ds8`, `-before`, `-after` are ignored, and files ending in
`_small` are skipped. A pair must have the same size. `--pairs DIR` takes one folder instead, holding `before/` and
`after/`, or `NAME-before.*` and `NAME-after.*`. Grey values below 18 in both pictures count as "no papyrus".

Then open `site/index.html`, or run `python3 -m http.server -d site`. Run the build again at any time: a surface
is redone only when its pictures or the tile options changed.

| option | default | effect |
|---|---|---|
| `--scale` | 0.625 | size of the sharpest tiles relative to the pictures; 0.5 is smaller, 1 is full size |
| `--quality` | 60 | JPEG or WebP quality |
| `--format` | jpg | `webp` fits full-size tiles (`--scale 1 --quality 75`) in about the same space, but builds about four times slower |
| `--tile` | 512 | tile size: 256, 512 or 1024 |
| `--copy-full` | off | put the full pictures in the site for download (adds their full size) |
| `--only NAME ...` | all | build only these surfaces; the page then lists only these |

A 22,000 x 6,000 pixel surface takes 5 to 13 MB with the defaults, both pictures together. Coordinates on the page
and in links are always pixels of the full picture, whatever `--scale` is.

## site.json

`site.json` in this folder is the one of the published page; change it for your own.

- `title`, `what`, `measured`, `caveat`, `licence`, `links`: the texts. `before_name`, `after_name`: the picture labels.
- `before_url`, `after_url`: where the full pictures can be downloaded, with `{surface}` in place of the name.
  Left empty, no download link is shown.
- `surfaces`: per surface, any of `title`, `short` (thumbnail label), `note`, `order`, `before_url`, `after_url`, and
  `numbers`, an object of label and value shown as given.
- `places`: the list of places to look at: `surface`, `x`, `y`, `zoom` (screen pixels per picture pixel), `caption`.
  The page opens on the first one, or on number `start` (from 0). To find the values, go to the place and read them from the address.

Per-surface numbers can also come from a table: `--numbers table.csv`, with a `surface` column. `title`, `note`, `order`,
`before_url` and `after_url` are understood; every other column is shown as a number under its heading.

Surfaces are listed by the windings in their names (`...-w073-076`), unless `order` says otherwise.

## Host on GitHub Pages

Commit the `site` folder as `docs/` on the main branch, then choose Settings, Pages, "Deploy from a branch", `/docs`.
All addresses are relative, so any folder works. GitHub limits a published site to 1 GB and a file to 100 MB; put the full pictures
in a release or a data host and link them with `before_url` and `after_url`.

## What the page does to the pictures

Both go through the same fixed steps: grey 32 (blank papyrus) to 240 (certain ink) is stretched to the full
range, then coloured as dark ink on light papyrus. "Contrast" raises both by the same factor. Nothing is sharpened.
Browsers cannot read pixel values from disk pages, so the page does not show them.

## Links

`#s=SURFACE&x=..&y=..&z=..&m=divider|side|one`, and optionally `d` (divider, 0 to 1), `light=1`, `g` (contrast),
`p=x,y` (a mark, set with shift + click).

## Test

    node test_page.js site BEFORE_DIR AFTER_DIR screenshots

Needs Playwright with Chromium, and at least two surfaces. It drives the page over http, from disk and as a phone, and
measures the shift between the screen and the source pictures.

## Licence

Code: MIT. Pictures: CC BY-NC 4.0, Vesuvius Challenge.

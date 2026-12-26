"""Write an improved ink picture of a PHerc. Paris. 4 surface the way the organisers store theirs, so that the tools of the Vesuvius Challenge open it:
a ds8 JPEG (VC3D's ink overlay, any viewer, `stichoi`) and an OME-Zarr of the same pixels (napari, neuroglancer, the python packages)."""
import json
import os
import re
import shutil
import urllib.error
import urllib.request
import zlib

import cv2
import numpy as np

SCROLL, SCAN, UM, LEVELS, CHUNK = "PHercParis4", "2.4um-0.22m-78keV-volume-20260411134726", 19.2, 5, 1024
THEIRS = "20260417190342-new_canon_autoresearch_recipe-tile256-stride128"      # the organisers' model, whose picture was improved
OURS = "stichoi-sharpened"
WEB, CACHED = "https://vesuvius-challenge-open-data.s3.amazonaws.com/", "s3/vesuvius-challenge-open-data/"


def segment_of(path):
    """The segment's folder name in a path, such as 20260701183151-w128-129 or 20231016151002; None if there is none. Of two, the last counts, with its windings."""
    m = re.findall(r"(?<!\d)(20\d{12}(?:-w\d{3}-\d{3})?)(?!\d)", str(path).replace("20260411134726", "").replace("20260417190342", ""))
    return max((s for s in m if s.startswith(m[-1])), key=len) if m else None


def place(segment, model=OURS, end="-ds8.jpg"):
    """Where the organisers keep, or would keep, a picture of the segment: the path inside their bucket."""
    folder = "ink-detection/downsampled" if end.endswith(".jpg") else "ink-detection"
    return f"{SCROLL}/segments/{segment}/{folder}/{SCROLL}-{segment.split('-')[0]}-{SCAN}-{model}{end}"


def size_of(segment):
    """(height, width) that a ds8 picture of the segment must have, from the organisers' surface volume; None without a connection."""
    try:
        with urllib.request.urlopen(f"{WEB}{SCROLL}/segments/{segment}/surface-volumes/{SCAN}.zarr/3/.zarray", timeout=30) as r:
            return tuple(json.load(r)["shape"][1:])
    except urllib.error.HTTPError as e:
        raise ValueError(f"{segment}: the organisers have no 2.4 um surface volume of it (HTTP {e.code}); give the full folder name, as 20260701183151-w128-129") from e
    except OSError:
        return None


def halve(im):
    """Half the size, each pixel the mean of up to four; odd sides are rounded up, as in the organisers' pyramids."""
    im = np.pad(im, [(0, s % 2) for s in im.shape], "edge").astype(np.uint16)
    return ((im[::2, ::2] + im[1::2, ::2] + im[::2, 1::2] + im[1::2, 1::2] + 2) // 4).astype(np.uint8)


def write_zarr(path, im, um=UM):
    """An OME-Zarr 0.4 (Zarr 2) of one grey picture: axes y and x, micrometres, 5 levels, zlib. Empty blocks are left out."""
    os.makedirs(path)
    data = []
    for level in range(LEVELS):
        if level:
            im = halve(im)
        os.makedirs(f"{path}/{level}")
        _json(f"{path}/{level}/.zarray", dict(zarr_format=2, shape=im.shape, chunks=[CHUNK, CHUNK], dtype="|u1", compressor=dict(id="zlib", level=6),
                                              fill_value=0, order="C", filters=None, dimension_separator="/"))
        for y in range(0, im.shape[0], CHUNK):
            os.makedirs(f"{path}/{level}/{y // CHUNK}")
            for x in range(0, im.shape[1], CHUNK):
                part = im[y:y + CHUNK, x:x + CHUNK]
                if part.any():
                    block = np.zeros((CHUNK, CHUNK), np.uint8)
                    block[:part.shape[0], :part.shape[1]] = part
                    with open(f"{path}/{level}/{y // CHUNK}/{x // CHUNK}", "wb") as f:
                        f.write(zlib.compress(block, 6))
        data.append(dict(path=str(level), coordinateTransformations=[dict(type="scale", scale=[um * 2 ** level] * 2)]))
    axes = [dict(name=a, type="space", unit="micrometer") for a in "yx"]
    _json(f"{path}/.zgroup", dict(zarr_format=2))
    _json(f"{path}/.zattrs", dict(multiscales=[dict(version="0.4", axes=axes, datasets=data, type="mean")]))


def read_zarr(path, level=0):
    """The picture back from an OME-Zarr written here."""
    with open(f"{path}/{level}/.zarray") as f:
        h, w = json.load(f)["shape"]
    out = np.zeros((-(-h // CHUNK) * CHUNK, -(-w // CHUNK) * CHUNK), np.uint8)
    for y in range(0, h, CHUNK):
        for x in range(0, w, CHUNK):
            block = f"{path}/{level}/{y // CHUNK}/{x // CHUNK}"
            if os.path.exists(block):
                with open(block, "rb") as f:
                    out[y:y + CHUNK, x:x + CHUNK] = np.frombuffer(zlib.decompress(f.read()), np.uint8).reshape(CHUNK, CHUNK)
    return out[:h, :w]


def export(picture, out, segment=None, size=None):
    """Writes the JPEG and the OME-Zarr of a picture under the folder `out`, named as in the organisers' bucket. Returns the two paths."""
    im, segment = cv2.imread(str(picture), cv2.IMREAD_UNCHANGED), segment or segment_of(picture)
    if im is None or im.ndim != 2 or im.dtype != np.uint8:
        raise ValueError(f"{picture}: not an 8-bit grey picture")
    if not segment:
        raise ValueError(f"{picture}: the name does not tell the segment: add --segment")
    if size and tuple(size) != im.shape:
        raise ValueError(f"{picture}: {im.shape[1]} x {im.shape[0]} pixels, but a ds8 picture of {segment} has {size[1]} x {size[0]}: it would lie wrong on the surface")
    jpg, zarr = (os.path.join(out, *place(segment, end=e).split("/")) for e in ("-ds8.jpg", "-ds8.zarr"))
    os.makedirs(os.path.dirname(jpg), exist_ok=True)
    if str(picture).lower().endswith((".jpg", ".jpeg")):
        shutil.copyfile(picture, jpg)                                           # as it is, not compressed a second time
    elif not cv2.imwrite(jpg, im, [cv2.IMWRITE_JPEG_QUALITY, 90]):              # 90 is also the organisers' quality
        raise ValueError(f"{jpg}: cannot be written")
    shutil.rmtree(zarr, ignore_errors=True)
    write_zarr(zarr, im)
    back = cv2.imread(jpg, cv2.IMREAD_UNCHANGED)
    if not np.array_equal(read_zarr(zarr), im) or back is None or back.shape != im.shape:
        raise OSError(f"{out}: what was written does not read back; is the disk full?")
    return jpg, zarr


def labels(picture, out, segment, ink=.7, blank=.15):
    """Candidate ink labels from a picture, on its own grid: `inklabels` is 255 where the picture is above `ink`, `supervision` is 255 there and where it is
    below `blank`, and 0 in between, where nobody should teach or judge. Named like the organisers' labels. Returns the two paths."""
    im = cv2.imread(str(picture), 0)
    p, paths = (im.astype(np.float32) - 36) / 199, []
    for name, mask in (("inklabels", p > ink), ("supervision", (im >= 18) & ((p > ink) | (p < blank)))):
        f = os.path.join(out, SCROLL, "segments", segment, "ink-labels", f"2.4um-volume-20260411134726-{OURS}", name + ".zarr")
        shutil.rmtree(f, ignore_errors=True)
        write_zarr(f, mask.astype(np.uint8) * 255)
        paths.append(f)
    return paths


def cache_root():
    """VC3D's remote cache folder, found as VC3D finds it: the root in cache.json, else remote_cache_dir in VC3D.ini, else the default folder."""
    home = os.path.expanduser("~")
    config = os.environ.get("VC3D_CONFIG_DIR") or os.path.join(home, ".VC3D")
    if os.path.exists(os.path.join(config, "cache.json")):
        with open(os.path.join(config, "cache.json"), encoding="utf-8") as f:
            return json.load(f)["root"]
    if os.path.exists(os.path.join(config, "VC3D.ini")):
        with open(os.path.join(config, "VC3D.ini"), encoding="utf-8") as f:
            m = re.search(r"^\[viewer\][^\[]*?^remote_cache_dir\s*=\s*\"?([^\"\n]+)", f.read(), re.M | re.S)
        if m:
            return os.path.expanduser(m[1].strip())
    shared = next((d for d in ("/volpkgs", "/ephemeral") if os.path.isdir(d)), None)
    return os.path.join(shared or os.path.join(home, ".VC3D"), "remote_cache")


def show_in_vc3d(jpg, segment, root=None):
    """Puts our JPEG where VC3D keeps its download of the organisers' ds8 picture. VC3D then shows ours, under the organisers' label. Returns the file."""
    f = os.path.join(root or cache_root(), *(CACHED + place(segment, THEIRS)).split("/"))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    shutil.copyfile(jpg, f + ".part")
    os.replace(f + ".part", f)
    return f


def undo_in_vc3d(segment, root=None):
    """Takes our JPEG out of VC3D's cache again; VC3D downloads the organisers' picture when it is next shown."""
    f = os.path.join(root or cache_root(), *(CACHED + place(segment, THEIRS)).split("/"))
    there = os.path.exists(f)
    if there:
        os.remove(f)
    return f, there


def _json(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)

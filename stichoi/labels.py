"""Letter positions as files: boxes, places on the scan, the scribe's own letter shapes, and a label picture to train ink models on."""
import csv
import json
import os

import cv2
import numpy as np

from .alphabet import LETTERS


def _crop(a, x, y, w, h):
    """Window of size (h, w) centred on (x, y), zero outside."""
    m = np.float32([[1, 0, (w - 1) / 2 - x], [0, 1, (h - 1) / 2 - y]])
    return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR)


def _best_shift(a, b, reach):
    """Shift of b that fits a best, and the correlation there."""
    p = cv2.copyMakeBorder(a, reach, reach, reach, reach, cv2.BORDER_CONSTANT)
    if b.std() < 1e-3 or a.std() < 1e-3:
        return 0, 0, 0.
    c = cv2.matchTemplate(p, b, cv2.TM_CCOEFF_NORMED)
    c[~np.isfinite(c)] = 0
    _, v, _, (x, y) = cv2.minMaxLoc(c)
    return x - reach, y - reach, float(v)


def scribe(pictures, seen=.6, fewest=3):
    """The scribe's average shape of each letter. `pictures`: list of (ink picture, placed lines). Only letters that the picture alone shows count.
    Returns {letter: (shape 0 to 1, how many it was made from)} and the window size (h, w)."""
    every = [l for _, lines in pictures for r in lines for l in r["letters"]]
    if not every:
        return {}, (0, 0)
    h, w = int(np.median([l["h"] for l in every])), int(1.7 * np.median([l["w"] for l in every]))
    found = {}
    for a, lines in pictures:
        f = a.astype(np.float32) / 255
        for r in lines:
            for l in r["letters"]:
                if l["letter"] < 24 and l["seen"] >= seen:
                    found.setdefault(l["letter"], []).append(_crop(f, l["x"], l["y"], w, h))
    shapes = {}
    for c, crops in found.items():
        if len(crops) < fewest:
            continue
        m = np.mean(crops, 0)
        for _ in range(4):                                              # line the copies up on their own average
            moved = []
            for q in crops:
                x, y, _ = _best_shift(q, m, int(.15 * h))
                moved.append(cv2.warpAffine(q, np.float32([[1, 0, -x], [0, 1, -y]]), (w, h)))
            m = np.median(moved, 0) if len(moved) >= 8 else np.mean(moved, 0)
        shapes[c] = (_middle(m), len(crops))
    return shapes, (h, w)


def _middle(m):
    """Keep the strokes that hang together near the middle: neighbours leave smears at the sides."""
    b = (m > .35).astype(np.uint8)
    n, lab, st, mid = cv2.connectedComponentsWithStats(b)
    h, w = m.shape
    keep = [i for i in range(1, n) if abs(mid[i][0] - w / 2) < .3 * w and st[i][4] > .01 * h * w]
    return np.where(np.isin(lab, keep), m, 0).astype(np.float32) if keep else m


def verify(picture, lines, shapes, size, best=4, bare=.06, ink=128):
    """A second look at every place, without the reader: where there is ink, the scribe's shape of the letter must be among the `best` that fit it,
    of all his letters. Sets `rank` (1 is the best fit, None if there is no ink or no shape to compare) and takes `sure` back where the letter fails.
    Each line is first moved up or down to the height where its ink looks most like letters, whichever they are."""
    if not shapes:
        return
    k = 45 / size[0]                                                    # letters 45 pixels high are enough and fast
    a = cv2.resize(picture, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    names = list(shapes)
    small = [cv2.resize(shapes[c][0], None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for c in names]
    h, w = small[0].shape
    near, reach = int(.12 * h), int(.35 * h)                            # up or down: one letter, a whole line
    for r in lines:
        fits = []
        for l in r["letters"]:
            c = _crop(a, (l["x"] + .5) * k - .5, (l["y"] + .5) * k - .5, w + 2 * int(.3 * l["w"] * k), h + 2 * (near + reach))
            if c.std() < 1e-3:
                fits.append(np.zeros((len(names), 2 * (near + reach) + 1)))
                continue
            f = np.stack([cv2.matchTemplate(c, s, cv2.TM_CCOEFF_NORMED).max(1) for s in small])
            fits.append(np.where(np.isfinite(f), f, 0))
        fits = np.stack(fits)                                           # letter in line, shape, height
        dy = int(np.convolve(fits.max(1).mean(0), np.ones(3) / 3, "same")[near + 1:-near - 1].argmax()) + 1 - reach
        r["moved"] = dy / k
        for l, f in zip(r["letters"], fits):
            l["y"] += dy / k
            l["rank"] = None
            x0, x1, y0, y1 = (max(int(l[p] + s * l[q] / 2), 0) for p, q in ("xw", "yh") for s in (-1, 1))
            z = picture[y0:y1, x0:x1]
            if l["letter"] not in shapes or not z.size or (z >= ink).mean() < bare:
                continue
            v = f[:, dy + reach:dy + reach + 2 * near + 1].max(1)
            l["rank"] = 1 + int((v > v[names.index(l["letter"])]).sum())
            l["sure"] = l["sure"] and l["rank"] <= best


def draw(picture, lines, shapes=None, size=None, ink=128):
    """Label and mask, both of the picture's size, 0 or 255. The label holds the picture's ink inside the placed letters; with `shapes`, letters
    of which the picture shows less than half also get the scribe's shape. The mask covers placed, readable letters only: everything else is unlabelled."""
    label, mask = np.zeros(picture.shape, np.uint8), np.zeros(picture.shape, np.uint8)
    f = picture.astype(np.float32) / 255
    drawn = 0
    for r in lines:
        if not r["firm"]:
            continue
        for l in r["letters"]:
            if l["letter"] >= 24 or not l["sure"]:
                continue
            x0, x1 = (int(round(l["x"] + s * l["w"] / 2)) for s in (-1, 1))
            y0, y1 = (int(round(l["y"] + s * l["h"] / 2)) for s in (-1, 1))
            if x1 <= 0 or y1 <= 0 or x0 >= picture.shape[1] or y0 >= picture.shape[0]:
                continue
            z = np.s_[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
            shape = shapes.get(l["letter"]) if shapes else None
            if shapes is not None and shape is None and l["seen"] < .5:
                continue                                                # neither seen nor known: leave unlabelled
            if shape is not None and l["seen"] < .5:
                h, w = size
                dx, dy, v = _best_shift(_crop(f, l["x"], l["y"], w, h), shape[0], int(.12 * h))
                if v < .25:
                    if (picture[z] >= ink).mean() > .08:
                        continue                                        # ink is there but it is not this letter: leave unlabelled
                    dx = dy = 0
            mask[z] = 255
            label[z] = np.maximum(label[z], np.where(picture[z] >= ink, 255, 0).astype(np.uint8))
            if shape is not None and l["seen"] < .5:
                X, Y = int(round(l["x"] - (w - 1) / 2)) + dx, int(round(l["y"] - (h - 1) / 2)) + dy
                a, b = max(Y, 0), max(X, 0)
                if a >= min(Y + h, picture.shape[0]) or b >= min(X + w, picture.shape[1]):
                    continue
                s = shape[0][a - Y:picture.shape[0] - Y, b - X:picture.shape[1] - X] >= .5
                t = np.s_[a:a + s.shape[0], b:b + s.shape[1]]
                label[t] = np.maximum(label[t], np.where(s, 255, 0).astype(np.uint8))
                drawn += 1
    label[mask == 0] = 0
    return label, mask, drawn


# ---- the scan

class Mesh:
    """A tifxyz surface that covers the same area as the picture. Pixel to node follows vc_render_tifxyz, which made the published pictures."""

    def __init__(self, folder):
        import tifffile
        self.meta = json.load(open(os.path.join(folder, "meta.json")))
        try:
            self.p = np.stack([tifffile.imread(os.path.join(folder, c + ".tif")) for c in "xyz"], -1)
        except (ValueError, IndexError, tifffile.TiffFileError):
            raise ValueError(f"{folder}: x.tif, y.tif and z.tif are damaged or do not fit together; download them again") from None
        self.ok = self.p[..., 2] > 0

    def at(self, x, y, shape):
        """Volume position (x, y, z) of picture pixels, NaN where the surface has a hole. `shape` is the picture's."""
        h, w = self.ok.shape
        if abs(shape[0] / h / (shape[1] / w) - 1) > .01:
            raise ValueError(f"the surface ({h} x {w} nodes) and the picture ({shape[0]} x {shape[1]} pixels) do not have the same proportions")
        gy = (np.asarray(y, float) - .5 * (shape[0] - 1)) * h / shape[0] + h / 2
        gx = (np.asarray(x, float) - .5 * (shape[1] - 1)) * w / shape[1] + w / 2
        i, j = np.floor(gy).astype(int), np.floor(gx).astype(int)
        good = (i >= 0) & (j >= 0) & (i < h - 1) & (j < w - 1)
        i, j = np.clip(i, 0, h - 2), np.clip(j, 0, w - 2)
        a, b = (gy - i)[..., None], (gx - j)[..., None]
        good &= self.ok[i, j] & self.ok[i + 1, j] & self.ok[i, j + 1] & self.ok[i + 1, j + 1]
        q = (self.p[i, j] * (1 - b) + self.p[i, j + 1] * b) * (1 - a) + (self.p[i + 1, j] * (1 - b) + self.p[i + 1, j + 1] * b) * a
        return np.where(good[..., None], q, np.nan)


FIELDS = ["column", "line", "letter_in_line", "letter", "seen", "line_support", "shape_rank", "sure", "reader_sees", "x", "y", "w", "h"]


def rows(name, lines, mesh=None, shape=None):
    """One row per placed letter; line numbers and letters count from 1."""
    out = []
    for r in lines:
        for l in r["letters"]:
            out.append(dict(column=name, line=r["line"] + 1, letter_in_line=l["index"] + 1, letter=LETTERS[l["letter"]] if l["letter"] < 24 else "",
                            seen=round(l["seen"], 3), line_support=r["support"], shape_rank=l.get("rank") or "", sure=int(l["sure"]), reader_sees=LETTERS[l["other"]] if l.get("other") is not None else "", x=round(l["x"], 1), y=round(l["y"], 1), w=round(l["w"], 1), h=round(l["h"], 1)))
    if mesh is not None and out:
        q = mesh.at(np.array([o["x"] for o in out]), np.array([o["y"] for o in out]), shape)
        for o, v in zip(out, q):
            o.update({k: "" if np.isnan(u) else round(float(u), 1) for k, u in zip(("scan_x", "scan_y", "scan_z"), v)})
    return out


def write_rows(path, table):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS + ["scan_x", "scan_y", "scan_z"] * any("scan_x" in r for r in table))
        w.writeheader()
        w.writerows(table)


def overlay(picture, lines, least=0):
    """The picture with the letters of the transcription set under their ink. Trusted letters are green where the reader sees them and orange where
    their neighbours place them; letters whose place is not trusted are grey."""
    v = 255 - cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)
    xs = [l["x"] for r in lines for l in r["letters"]]
    ys = [l["y"] for r in lines for l in r["letters"]]
    if not xs:
        return v
    from PIL import Image, ImageDraw
    h = lines[0]["letters"][0]["h"]
    im = Image.fromarray(v)
    d, f = ImageDraw.Draw(im), _font(int(.42 * h))
    for r in lines:
        for l in r["letters"]:
            if l["letter"] < 24:
                d.text((l["x"], l["y"] + .62 * h), LETTERS[l["letter"]].replace("Σ", "Ϲ"), font=f, anchor="mm", 
                       fill=(150, 150, 150) if not l["sure"] else (0, 120, 60) if l["seen"] >= .5 else (215, 90, 0))
    return np.array(im)[max(int(min(ys) - h), 0):int(max(ys) + 1.2 * h), max(int(min(xs) - h), 0):int(max(xs) + h)]


def _font(size):
    from PIL import ImageFont
    import glob
    for f in ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf"] + sorted(glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)):
        try:
            t = ImageFont.truetype(f, size)
            if t.getmask("Ω").getbbox() and bytes(t.getmask("Ω")) != bytes(t.getmask("\uffff")) and bytes(t.getmask("Ϲ")) != bytes(t.getmask("\uffff")):
                return t
        except OSError:
            pass
    return ImageFont.load_default(size)

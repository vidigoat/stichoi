"""A second look at the ink of PHerc. Paris. 4: a small ink model reads the 2.4 um scan of a surface itself, and its picture is averaged with the
organisers' one. The layers it needs are downloaded piece by piece and not kept. It was taught on this scroll and does harm on PHerc. 1667."""
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/{}/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr"
LEVEL, FIRST, LAST, CHUNK = 2, 24, 88, 128                              # 9.6 um pixels; the 64 layers around the surface, averaged by fours to 16
TILE, EDGE = 1024, 32                                                   # pixels of the picture (19.2 um) done at a time, and the margin read around them
BLACK, WHITE, HOLE = 36, 235, 18                                        # grey values of the organisers' pictures; below HOLE there is no papyrus


def _conv(a, b, stride=1, wide=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, wide, wide, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class _Step(nn.Module):
    def __init__(self, c, wide=1):
        super().__init__()
        self.a, self.b = _conv(c, c, 1, wide), nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.relu(x + self.b(self.a(x)))


class Ink(nn.Module):
    """16 layers at 9.6 um in, ink at 19.2 um out; 1.2 million weights."""

    def __init__(self, w=32):
        super().__init__()
        h = w * 3 // 2
        self.d1 = nn.Sequential(nn.Conv2d(16, h, 4, 2, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU(), _Step(h))
        self.d2 = nn.Sequential(_conv(h, w * 2, 2), _Step(w * 2))
        self.d3 = nn.Sequential(_conv(w * 2, w * 3, 2), _Step(w * 3), _Step(w * 3, 2))
        self.d4 = nn.Sequential(_conv(w * 3, w * 4, 2), _Step(w * 4))
        self.u3, self.u2, self.u1, self.o = _conv(w * 7, w * 2), _conv(w * 4, w * 2), _conv(w * 2 + h, w), nn.Conv2d(w, 1, 1)

    def forward(self, x):
        def up(z):
            return F.interpolate(z, scale_factor=2, mode="nearest")
        a = self.d1(x)
        b = self.d2(a)
        c = self.d3(b)
        z = self.u3(torch.cat([up(self.d4(c)), c], 1))
        return self.o(self.u1(torch.cat([up(self.u2(torch.cat([up(z), b], 1))), a], 1)))[:, 0]


def load(path, only=None):
    """The models of a weights file, {name: weights}; `only` names those to use."""
    try:
        d = torch.load(path, map_location="cpu", weights_only=True)
        out = []
        for name, w in d.items():
            if only is None or name in only:
                out.append(Ink())
                out[-1].load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w.items()})
                out[-1].eval()
    except (RuntimeError, AttributeError, TypeError) as e:
        raise ValueError(f"{path}: not the weights of the ink model") from e
    if set(only or ()) - set(d):
        raise ValueError(f"{path}: has no model {', '.join(sorted(set(only) - set(d)))}; it has {', '.join(d)}")
    return out


def _get(url, size=None, headers=None):
    for k in range(6):
        try:
            d = urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60).read()
            if size is None or len(d) == size:
                return d
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except (OSError, http.client.HTTPException):                    # a broken connection or half an answer: ask again
            pass
        time.sleep(1 + k)
    raise OSError(f"{url}: download failed")


class Layers:
    """The surface volume of one segment, read from the web in windows."""

    def __init__(self, url):
        self.missing = 0
        self.url = f"{url.rstrip('/')}/{LEVEL}/"
        d = _get(self.url + ".zarray")
        if d is None:
            raise ValueError(f"{self.url}: no surface volume there")
        d = json.loads(d)
        self.shape = d["shape"]
        if d["chunks"][1:] != [CHUNK, CHUNK] or d["chunks"][0] < LAST or d.get("compressor") or d["dtype"] != "|u1":
            raise ValueError(f"{self.url}: stored in a way that this command cannot read in pieces")

    def window(self, y0, y1, x0, x1, pool):
        """16 averaged layers; places outside the volume are 0."""
        out = np.zeros((16, y1 - y0, x1 - x0), np.float32)

        def one(c):
            size = CHUNK * CHUNK
            d = _get(f"{self.url}0/{c[0]}/{c[1]}", (LAST - FIRST) * size, {"Range": f"bytes={FIRST * size}-{LAST * size - 1}"})
            if d is None:
                self.missing += 1
                return
            a = np.frombuffer(d, np.uint8).reshape(16, 4, CHUNK, CHUNK).mean(1)
            ya, xa = c[0] * CHUNK, c[1] * CHUNK
            t, b, l, r = max(ya, y0), min(ya + CHUNK, y1), max(xa, x0), min(xa + CHUNK, x1)
            out[:, t - y0:b - y0, l - x0:r - x0] = np.floor(a[:, t - ya:b - ya, l - xa:r - xa])
        cells = [(i, j) for i in range(y0 // CHUNK, (min(y1, self.shape[1]) + CHUNK - 1) // CHUNK) for j in range(x0 // CHUNK, (min(x1, self.shape[2]) + CHUNK - 1) // CHUNK)]
        list(pool.map(one, cells))
        return out


def sharpen(nets, layers, image, x0=0, x1=None, log=print, third=None):
    """The organisers' picture (ds8, 19.2 um per pixel) averaged with the ink the models see in the layers and, if given, with a `third` picture of the
    same grid and grey values, 0 where it shows nothing (see map3d.py). Outside x0 to x1 the picture stays as it is."""
    h, w = image.shape
    x1 = min(x1 or w, w)
    if abs(layers.shape[1] / 2 - h) > 16 or abs(layers.shape[2] / 2 - w) > 16:
        raise ValueError(f"the picture has {w} x {h} pixels, this segment needs about {layers.shape[2] // 2} x {layers.shape[1] // 2}: use the organisers' ds8 picture of the 2.4 um scan")
    out, hole = image.copy(), image < HOLE
    torch.set_flush_denormal(True)
    tiles = [(y, x) for y in range(0, h, TILE) for x in range(x0, x1, TILE)]
    with ThreadPoolExecutor(32) as pool:
        for n, (y, x) in enumerate(tiles):
            yb, xb = min(y + TILE, h), min(x + TILE, x1)
            if hole[y:yb, x:xb].mean() > .97:
                continue
            ya, xa = max(0, y - EDGE), max(0, x - EDGE)
            v = layers.window(2 * ya, 2 * (yb + EDGE), 2 * xa, 2 * (xb + EDGE), pool)
            full = np.zeros((16, *((s + 31) // 32 * 32 for s in v.shape[1:])), np.float32)
            full[:, :v.shape[1], :v.shape[2]] = v
            z = torch.from_numpy((full - 70) / 40)[None]
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                p = sum(net(z)[0].float().sigmoid() for net in nets).numpy() / len(nets)
            own = p[y - ya:yb - ya, x - xa:xb - xa]
            seen = np.clip((image[y:yb, x:xb].astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)
            mean = (seen + own) / 2
            if third is not None:
                more = third[y:yb, x:xb].astype(np.float32)
                mean = np.where(more > 0, (seen + own + np.clip((more - BLACK) / (WHITE - BLACK), 0, 1)) / 3, mean)
            top, left = 2 * (y - ya), 2 * (x - xa)
            empty = cv2.resize((v[:, top:top + 2 * (yb - y), left:left + 2 * (xb - x)] == 0).all(0).astype(np.uint8), (xb - x, yb - y), interpolation=cv2.INTER_NEAREST) > 0
            out[y:yb, x:xb] = np.where(hole[y:yb, x:xb] | empty, image[y:yb, x:xb], mean * (WHITE - BLACK) + BLACK)
            log(f"  {n + 1} of {len(tiles)} pieces")
    return out


def folder(segment):
    """The segment's full folder name: the organisers' file names leave out the windings (20260701183151 for 20260701183151-w128-129)."""
    d = _get(f"{URL.split('PHercParis4')[0]}?list-type=2&delimiter=/&prefix=PHercParis4/segments/{segment}")
    names = re.findall(r"<Prefix>PHercParis4/segments/([^/<]+)/</Prefix>", (d or b"").decode())
    if segment in names or not names:
        return segment
    if len(names) > 1:
        raise ValueError(f"{segment}: which one? {', '.join(names)}: add --segment")
    return names[0]


def published(segment):
    """The organisers' ds8 ink picture of a segment on the 2.4 um scan, downloaded."""
    root = URL.split("PHercParis4")[0]
    d = _get(f"{root}?list-type=2&prefix=PHercParis4/segments/{segment}/ink-detection/downsampled/")
    names = [k for k in re.findall(r"<Key>([^<]*)", (d or b"").decode()) if "-2.4um" in k and "20260417190342" in k and k.endswith("ds8.jpg")]
    if not names:
        raise ValueError(f"{segment}: no such file, and no segment of PHerc. Paris. 4 with a 2.4 um ink picture")
    return cv2.imdecode(np.frombuffer(_get(root + names[0]), np.uint8), 0)


def segment_of(path):
    """The segment's name in the organisers' file names, or None."""
    m = re.search(r"PHercParis4-(.+?)-2\.4um", str(path))
    return m and m.group(1)

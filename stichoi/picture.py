"""Ink pictures: loading them at the reader's scale and following the rows of writing."""
import os
import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks

HEIGHT = 56                                                             # of a line strip, pixels at reading scale
ABOVE = 27                                                              # of them lie above the line's centre
READING_UM = 76.8                                                       # pixel size the reader was trained for
_SLOPES = np.linspace(-.18, .18, 19)


def pixel_um(path):
    """Pixel size from an organisers' file name, such as ...-2.4um-...-ds8.jpg; None if the name does not say."""
    n = os.path.basename(path)
    u, d = re.search(r"(\d+(?:\.\d+)?)um-", n), re.search(r"-ds(\d+)\.\w+$", n)
    return float(u[1]) * (int(d[1]) if d else 1) if u else None


class Picture:
    """An ink picture at reading scale. `scale` is reading pixels per picture pixel; `mirrored` reads it flipped left to right."""

    def __init__(self, source, um=None, zoom=1., mirrored=False):
        if isinstance(source, str) and not os.path.exists(source):
            raise FileNotFoundError(f"{source}: no such file")
        a = cv2.imread(source, 0) if isinstance(source, str) else source
        if a is None:
            raise ValueError(f"{source}: not a picture that can be opened")
        if a.ndim != 2 or a.dtype != np.uint8:
            raise ValueError("an ink picture must be grey with 8 bits per pixel")
        um = um or (pixel_um(source) if isinstance(source, str) else None)
        if not um:
            raise ValueError("the file name does not tell the pixel size: give it with --um, in micrometres")
        self.full, self.um, self.mirrored = a.shape, um, mirrored
        if not um > 0:
            raise ValueError("the pixel size must be above 0")
        self.scale = um / READING_UM * zoom
        if self.scale > 1.5:
            raise ValueError(f"{um} micrometres per pixel is too coarse to read letters")
        if min(a.shape) * self.scale < 1:
            raise ValueError(f"at {um} micrometres per pixel this picture is smaller than a letter: check --um")
        a = cv2.resize(a, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        if mirrored:
            a = a[:, ::-1]
        hole = a < 18                                                   # outside the papyrus: darker than any reading
        a = np.clip((a - 36) / 199, 0, 1)
        a[hole] = 0
        self.a, self.inside = np.ascontiguousarray(a), ~hole

    def to_full(self, x, y):
        """Reading-scale positions as (x, y) on the picture as given."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.mirrored:
            x = self.a.shape[1] - 1 - x
        return (x + .5) * self.full[1] / self.a.shape[1] - .5, (y + .5) * self.full[0] / self.a.shape[0] - .5


def blend(first, others):
    """One picture from several ink pictures of the same surface: the brightest value at each place, at the size of the first. A place that only one
    scan covers, or that only one model sees, is kept."""
    out = first.copy()
    for o in others:
        if abs(o.shape[0] / o.shape[1] * first.shape[1] / first.shape[0] - 1) > .03:
            raise ValueError("the pictures do not have the same proportions, so they do not show the same surface")
        out = np.maximum(out, cv2.resize(o, first.shape[::-1], interpolation=cv2.INTER_AREA if o.shape[0] > first.shape[0] else cv2.INTER_CUBIC))
    return out


def rows(a, step=60, window=240, shortest=4, apart=48):
    """Follow the rows of writing. The local slope is measured first, so tilted columns are followed too.
    Returns a list of (x, y) arrays along each row."""
    h, w = a.shape
    soft = np.minimum(cv2.GaussianBlur(a, (0, 0), 1.5), .8)
    xs = np.arange(window // 2, w - window // 2, step)
    if not len(xs):
        return []
    parts = 12
    width = window // parts
    profiles, strength = [], []
    for x in xs:
        c = soft[:, x - window // 2:x + window // 2].reshape(h, parts, width).mean(2)
        q = []
        for s in _SLOPES:
            r = np.zeros(h)
            for k in range(parts):
                r += np.roll(c[:, k], -int(round(s * (k - (parts - 1) / 2) * width)))
            r /= parts
            r = r / (.03 + np.sqrt(np.maximum(uniform_filter1d(r, 181), 0)))
            q.append(uniform_filter1d(r, 25) - uniform_filter1d(r, 75))
        q = np.array(q)
        profiles.append(q)
        strength.append(uniform_filter1d(np.maximum(q, 0) ** 2, 301, axis=1))
    slope = uniform_filter1d(np.array(strength), 5, axis=0).argmax(1)
    active, done = [], []
    for i, x in enumerate(xs):
        k = slope[i]
        b = gaussian_filter1d(profiles[i][k, np.arange(h)], 2)
        peaks, _ = find_peaks(b, distance=apart, prominence=.02)
        used, going = set(), []
        for t in active:
            last = t[1][-1]
            y = last + _SLOPES[k[int(np.clip(last, 0, h - 1))]] * step
            near = [(abs(p - y), p) for p in peaks if p not in used and abs(p - y) < 15]
            if near:
                p = min(near)[1]
                used.add(p)
                t[0].append(x)
                t[1].append(.35 * y + .65 * p)
                t[2] = 0
                going.append(t)
                continue
            t[2] += 1
            if t[2] > 3:
                done.append(t)
            else:
                t[0].append(x)
                t[1].append(y)
                going.append(t)
        for p in peaks:
            if p not in used and all(abs(p - t[1][-1]) > 28 for t in going):
                going.append([[x], [float(p)], 0])
        active = going
    return [(np.array(t[0]), gaussian_filter1d(np.array(t[1]), 1.2)) for t in done + active if len(t[0]) >= shortest]


def strip(a, row, window=240):
    """The picture along one row, straightened: first column, centre height per column, strip of HEIGHT pixels."""
    x0, x1 = max(0, row[0][0] - window // 2), min(a.shape[1], row[0][-1] + window // 2)
    x = np.arange(x0, x1).astype(np.float32)
    y = np.interp(x, row[0], row[1]).astype(np.float32)
    my = y[None] + np.arange(HEIGHT, dtype=np.float32)[:, None] - ABOVE
    return int(x0), y, cv2.remap(a, np.tile(x, (HEIGHT, 1)), my, cv2.INTER_LINEAR)

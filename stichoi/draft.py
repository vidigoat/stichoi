"""Reading a picture without knowing its text: every letter gets a probability from the ink and from how Greek letters follow each other.
Only letters that are likely enough are shown, and only where the rows together read more like Greek than like Greek backwards."""
import csv
import os

import numpy as np

from .alphabet import FREQUENCY, LETTERS
from .picture import rows as follow
from .picture import strip
from .reader import FRAME, Line

SHOWN, FIRM = .4, .5                                                    # limits for the probability of a letter; hit rates in docs/tests.md
WIDE = 5                                                                # letters missing that end a stretch of writing
GREEK = 5.                                                              # nats by which a stretch and its neighbours must read better forwards; mirrored pictures reach 4.1
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "greek4.npz")


def look_often(net, picture, shifts=(-3, 0, 3), widths=(.92, 1., 1.08)):
    """Like reader.read, but every row is read nine times, a little higher or lower and narrower or wider, and the probabilities are averaged."""
    import cv2
    import torch
    out = []
    for r in follow(picture.a):
        total = 0.
        for d in shifts:
            s = strip(picture.a, (r[0], r[1] + d))[2]
            steps = s.shape[1] // FRAME
            for w in widths:
                q = s[:, :steps * FRAME] if w == 1 else cv2.resize(s[:, :steps * FRAME], (int(round(steps * w)) * FRAME, len(s)), interpolation=cv2.INTER_LINEAR)
                with torch.no_grad():
                    p = net(torch.tensor(q[None, None]))[:, 0].exp().numpy()
                at = np.clip((np.arange(steps) + .5) * len(p) / steps - .5, 0, len(p) - 1)
                i = np.floor(at).astype(int)
                f = (at - i)[:, None]
                total = total + p[i] * (1 - f) + p[np.minimum(i + 1, len(p) - 1)] * f
        x0, y, _ = strip(picture.a, r)
        out.append(Line(r, x0, y, total / (len(shifts) * len(widths))))
    return out


def count(texts, path=MODEL):
    """Writes the letter model: how often each run of 4 letters occurs in `texts` (arrays of letters)."""
    c = np.zeros(24 ** 4, np.int64)
    for a in texts:
        w = np.lib.stride_tricks.sliding_window_view(np.asarray(a, np.int64), 4)
        w = w[(w < 24).all(1)]
        c += np.bincount(w @ (24 ** np.arange(4)[::-1]), minlength=24 ** 4)
    np.savez_compressed(path, runs=c.astype(np.uint32))


def model(path=MODEL, weight=.6):
    """Chance of a letter after the three before it, and the same for text read backwards. Rare runs lean on shorter ones."""
    runs, out = np.load(path)["runs"].astype(float).reshape((24,) * 4), []
    for r in (runs, runs.transpose(3, 2, 1, 0)):
        p = r.sum((0, 1, 2)) + 1
        p = p / p.sum()
        for k in (2, 3, 4):
            t = r.sum(tuple(range(4 - k))) if k < 4 else r
            kinds = np.maximum((t > 0).sum(-1, keepdims=True), 1)
            p = (t + kinds * p) / (t.sum(-1, keepdims=True) + kinds)
        p = p ** weight
        out.append((p / p.sum(-1, keepdims=True)).astype(np.float32))
    return out


def letters(p):
    """[(step, share of each letter)] for each letter the reader sees, whichever it is."""
    a, ink, found, i = p.argmax(1), 1 - p[:, 24], [], 0
    while i < len(a):
        j = i + 1
        if a[i] != 24:
            while j < len(a) and a[j] == a[i]:
                j += 1
            found.append((float(np.average(np.arange(i, j), weights=ink[i:j])), p[i:j, :24].sum(0)))
        i = j
    return found


def stretches(p):
    """Cuts one row where the writing stops. Returns lists of (step or -1 for a missing letter, evidence for each letter)."""
    f = letters(p)
    if len(f) < 3:
        return []
    x = np.array([q[0] for q in f])
    pitch = min(max(np.median(np.diff(x)), 6), 15)
    out = [[]]
    for k, (at, q) in enumerate(f):
        if k:
            missing = int(round((x[k] - x[k - 1]) / pitch)) - 1
            if missing >= WIDE:
                out.append([])
            else:
                out[-1] += [(-1, None)] * max(missing, 0)
        q = .76 * q / q.sum() + .01
        out[-1].append((at, ((q / FREQUENCY) ** .7).astype(np.float32)))
    return [s for s in out if sum(e is not None for _, e in s) >= 3]


_START = np.einsum("i,j,k->ijk", FREQUENCY, FREQUENCY, FREQUENCY).astype(np.float32)
SPECK = .03                                                             # chance that a letter seen is no letter


def forward(s, m):
    a, states, fit = _START, [], 0.
    for _, e in s:
        states.append(a)
        b = np.einsum("ijk,ijkl->jkl", a, m, optimize=True)
        if e is not None:
            b = b * e * (1 - SPECK) + a * SPECK
        n = b.sum()
        fit += float(np.log(n))
        a = b / n
    return states, fit


def posterior(s, m, states=None):
    """[(step, probability of each letter)] for the letters seen in a stretch; what is missing to 1 is the chance of a speck."""
    states = states or forward(s, m)[0]
    b, out = np.ones((24,) * 3, np.float32), []
    for (at, e), a in zip(s[::-1], states[::-1]):
        if e is None:
            b = np.einsum("ijkl,jkl->ijk", m, b, optimize=True)
        else:
            q = np.einsum("ijk,ijkl,jkl->l", a, m, b, optimize=["einsum_path", (0, 1), (0, 1)]) * e * (1 - SPECK)
            no = float((a * b).sum()) * SPECK
            out.append((at, q / (q.sum() + no)))
            b = np.einsum("ijkl,jkl->ijk", m, e * b, optimize=True) * (1 - SPECK) + b * SPECK
        b = b / b.mean()
    return out[::-1]


def draft(net, picture, lines=None):
    """Reads a Picture. Returns stretches of writing as dicts: row, x0, x1, y (reading scale), greek (how much better the stretch and the ones around it
    read forwards than backwards) and letters: (x, y, letter, probability)."""
    m, back = model()
    out = []
    for n, l in enumerate(look_often(net, picture) if lines is None else lines):
        for s in stretches(l.p):
            states, fit = forward(s, m)
            xs = [l.x0 + int((at + .5) * FRAME) for at, _ in s if at >= 0]
            out.append(dict(row=n, x0=xs[0], x1=xs[-1], y=float(l.at((xs[0] + xs[-1]) / 2)), own=fit - forward(s, back)[1], s=s, states=states, line=l))
    for r in out:
        near = [q for q in out if abs(q["y"] - r["y"]) < 480 and min(q["x1"], r["x1"]) - max(q["x0"], r["x0"]) > .5 * min(q["x1"] - q["x0"], r["x1"] - r["x0"])]
        r["greek"] = sum(q["own"] for q in near)
    for r in out:
        l, s, states = r.pop("line"), r.pop("s"), r.pop("states")
        r["letters"] = []
        if r["greek"] >= GREEK:
            for at, q in posterior(s, m, states):
                x = l.x0 + int((at + .5) * FRAME)
                r["letters"].append((x, float(l.at(x)), int(q.argmax()), float(q.max())))
    return out


def rows(picture, got, mesh=None):
    """One dict per letter for a table, in pixels of the picture as given."""
    out = []
    for n, r in enumerate(got):
        for i, (x, y, c, p) in enumerate(r["letters"]):
            fx, fy = picture.to_full(x, y)
            out.append(dict(stretch=n + 1, row=r["row"] + 1, place=i + 1, letter=LETTERS[c], probability=round(p, 3), shown=int(p >= SHOWN),
                            x=round(float(fx), 1), y=round(float(fy), 1)))
    if mesh and out:
        for r, q in zip(out, mesh.at([r["x"] for r in out], [r["y"] for r in out], picture.full)):
            r.update(zip(("scan_x", "scan_y", "scan_z"), ["" if not np.isfinite(v) else round(float(v), 1) for v in q]))
    return out


def lines(got, least=SHOWN):
    """The draft as text, stretch by stretch from left to right and top to bottom of each block of writing; a dot is a letter seen but not read."""
    out, left = [], sorted((r for r in got if r["letters"]), key=lambda r: r["x0"])
    while left:
        first = left[0]
        block = [r for r in left if min(r["x1"], first["x1"]) - max(r["x0"], first["x0"]) > .5 * min(r["x1"] - r["x0"], first["x1"] - first["x0"])]
        left = [r for r in left if not any(r is b for b in block)]
        out.append([(r, "".join(LETTERS[c] if p >= least else "·" for _, _, c, p in r["letters"])) for r in sorted(block, key=lambda r: r["y"])])
    return out


def overlay(picture, image, got):
    """The picture with the letters shown set under their ink: dark green from FIRM on, light green below."""
    import cv2
    from PIL import Image, ImageDraw

    from .labels import _font
    im = Image.fromarray(255 - cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
    size = 28 / picture.scale
    d, f = ImageDraw.Draw(im), _font(max(int(size), 8))
    for r in got:
        for x, y, c, p in r["letters"]:
            if p >= SHOWN:
                fx, fy = picture.to_full(x, y)
                d.text((float(fx), float(fy) + 1.1 * size), LETTERS[c].replace("Σ", "Ϲ"), font=f, anchor="mm", fill=(0, 100, 40) if p >= FIRM else (70, 180, 90))
    return np.array(im)

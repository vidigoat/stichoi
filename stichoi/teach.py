"""Teaching the reader a new hand from lines whose text is known, mixed with lines made from fonts so that it keeps what it knew."""
import glob

import cv2
import numpy as np
import torch

from .alphabet import FREQUENCY, LETTERS
from .picture import HEIGHT, strip
from .reader import FRAME, Net

_WIDTH = 640


class Fonts:
    """Lines of random Greek letters drawn with the fonts of this computer, roughened to look like an ink picture."""

    def __init__(self, folders=("/usr/share/fonts", "/Library/Fonts", "C:/Windows/Fonts")):
        from PIL import ImageFont
        self.fonts, self.kept = [], {}
        for f in sorted(g for d in folders for e in ("ttf", "otf") for g in glob.glob(f"{d}/**/*.{e}", recursive=True)):
            try:
                t = ImageFont.truetype(f, 30)
                shapes = {bytes(t.getmask(c)) for c in LETTERS.replace("Σ", "Ϲ")}
                if len(shapes) == 24 and bytes(t.getmask("\uffff")) not in shapes and all(t.getmask(c).getbbox() for c in LETTERS):
                    self.fonts.append(t)
            except OSError:
                pass

    def glyph(self, rng, c):
        from PIL import Image, ImageDraw
        k = int(rng.integers(len(self.fonts))), int(c)
        if k not in self.kept:
            im = Image.new("L", (60, 60), 0)
            ImageDraw.Draw(im).text((12, 8), LETTERS.replace("Σ", "Ϲ")[c], font=self.fonts[k[0]], fill=255)
            a = np.array(im)
            y, x = np.where(a > 60)
            self.kept[k] = a[y.min():y.max() + 1, x.min():x.max() + 1]
        return self.kept[k]

    def line(self, rng):
        im, x, text = np.zeros((HEIGHT, _WIDTH), np.float32), int(rng.integers(0, 30)), []
        size, gap, wide = rng.uniform(.75, 1.15), rng.uniform(0, 22), rng.uniform(.85, 1.5)
        base, tilt = rng.uniform(38, 46), rng.uniform(-.015, .015)
        while True:
            c = int(rng.choice(24, p=FREQUENCY))
            g = self.glyph(rng, c)
            w, h = max(2, int(g.shape[1] * size * wide * rng.uniform(.88, 1.12))), max(3, int(g.shape[0] * size * rng.uniform(.88, 1.12)))
            if x + w >= _WIDTH - 4:
                break
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            y = int(base + tilt * x - h + (9 * size if LETTERS[c] in "ΡΦΨ" and h > 30 else 0) + rng.normal(0, 1))
            top = max(0, y)
            g = g[top - y:][:HEIGHT - top]
            if len(g):
                im[top:top + len(g), x:x + w] = np.maximum(im[top:top + len(g), x:x + w], g)
            text.append(c)
            x += w + max(-2, int(gap + rng.normal(0, 1.8)))
            if rng.random() < .04:
                x += int(rng.integers(8, 40))
        return _rough(rng, im), text


def _rough(rng, im):
    """Thicker or thinner strokes, breaks, blobs and speckle."""
    h, w = im.shape
    k = int(rng.integers(1, 6))
    if k > 1:
        im = cv2.dilate(im, np.ones((k, k)))
    q = int(rng.integers(6, 14))
    im = im * (cv2.resize(rng.random((h // q + 1, w // q + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) > rng.uniform(0, .4))
    im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), rng.uniform(.7, 2.2))
    n = cv2.GaussianBlur((rng.random((h, w)) < rng.uniform(0, .02)).astype(np.float32), (0, 0), rng.uniform(.8, 1.8)) * rng.uniform(4, 10)
    im = np.clip(im * rng.uniform(1, 2.2), 0, 1) + .6 * n
    return np.clip(im + rng.normal(0, .03, im.shape), 0, 1).astype(np.float32)


def _vary(rng, s):
    """A real line, slightly changed each time it is shown."""
    h, w = s.shape
    a, b = rng.uniform(.9, 1.1), rng.uniform(.85, 1.18)
    m = np.float32([[b, rng.uniform(-.12, .12), 0], [rng.uniform(-.008, .008), a, (1 - a) * h / 2 + rng.normal(0, 1.5)]])
    m[0, 2] = max(0, -m[0, 1] * h)
    s = cv2.warpAffine(s, m, (int(w * b + abs(m[0, 1]) * h) + 4, h))
    if rng.random() < .3:
        s = (cv2.dilate if rng.random() < .5 else cv2.erode)(s, np.ones((2, 2)))
    if rng.random() < .4:
        q = int(rng.integers(6, 14))
        s = s * (cv2.resize(rng.random((h // q + 1, s.shape[1] // q + 1)).astype(np.float32), (s.shape[1], h), interpolation=cv2.INTER_CUBIC) > rng.uniform(0, .3))
    return np.clip(s.astype(np.float32) * rng.uniform(.7, 1.3) + rng.normal(0, .03, s.shape), 0, 1).astype(np.float32)


def lines_of(picture, lines, placed, clear=.5, share=.25, support=1.5):
    """Training lines (strip, letters) from placed lines whose every letter is known that stand clearly in their place
    and of which the reader already reads some letters.
    A line with letters unknown to the editors is cut to its longest known run."""
    out = []
    for r in placed:
        run, best = [], []
        for l in r["letters"] + [dict(letter=24)]:
            if l["letter"] >= 24:
                best, run = max(best, run, key=len), []
            else:
                run.append(l)
        if not r["firm"] or r["support"] < support or len(best) < 8 or np.mean([l["sure"] for l in best]) < .8 or np.mean([l["seen"] >= clear for l in best]) < share:
            continue
        s = strip(picture.a, lines[r["row"]].row)[2]
        a, b = best[0]["steps"][0] * FRAME - 14, (best[-1]["steps"][1] + 1) * FRAME + 14
        out.append((s[:, max(a, 0):b], [l["letter"] for l in best]))
    return out


def teach(net, known, steps=600, rate=8e-4, seed=0, fonts=None, log=print, batch=(10, 10)):
    """A copy of `net` trained on `known` (strip, letters), half of every batch, and on font lines, the other half."""
    if len(known) < 10:
        raise ValueError(f"{len(known)} clear lines are too few to teach a hand; 10 is the least, 50 is good")
    fonts = fonts or Fonts()
    if not fonts.fonts:
        raise ValueError("no font with Greek letters found on this computer; install one, for example DejaVu Sans")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = Net()
    n.load_state_dict(net.state_dict())
    n.train()
    op = torch.optim.AdamW(n.parameters(), rate, weight_decay=2e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(op, rate, steps, pct_start=.05)
    loss, run = torch.nn.CTCLoss(blank=24, reduction="none", zero_infinity=True), None
    for i in range(steps):
        items = [(lambda s, y: (_vary(rng, s), y))(*known[rng.integers(len(known))]) for _ in range(batch[0])] + [fonts.line(rng) for _ in range(batch[1])]
        w = (max(s.shape[1] for s, _ in items) + 7) // 4 * 4
        x = np.zeros((len(items), 1, HEIGHT, w), np.float32)
        for j, (s, _) in enumerate(items):
            x[j, 0, :, :s.shape[1]] = s
        size = torch.tensor([len(y) for _, y in items])
        o = n(torch.tensor(x))
        e = (loss(o, torch.tensor([int(c) for _, y in items for c in y]), torch.full((len(items),), len(o)), size) / size).mean()
        op.zero_grad()
        e.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 5)
        op.step()
        plan.step()
        run = e.item() if run is None else .98 * run + .02 * e.item()
        if log and (i + 1) % 50 == 0:
            log(f"step {i + 1} of {steps}, loss {run:.3f}")
    return n.eval()

"""Repeats two tests of the clearer PHerc. Paris. 4 pictures in docs/tests.md, on the 2023 surfaces with published columns.

    python tests/paris4.py work/      # downloads the organisers' pictures
    python tests/clearer.py work/     # about 5 minutes; needs `pip install zarr` for the human labels

1. Letters of the open edition that the letter reader gets right, on columns that neither it nor the ink models were taught.
2. Agreement with the organisers' human ink labels, against their picture as it is and blurred.
Ours are read from data/clearer/."""
import glob
import os
import sys
import urllib.request

import cv2
import numpy as np

from stichoi import find, reader, score
from stichoi.library import Library, transcription
from stichoi.picture import Picture

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {"Col -6", "Col -7", "Col -8", "Col -12", "Col -15"}             # taught to the reader and the ink models; -15 lies partly in a window of one
LABELS = "20230702185753 20230929220926 20231007101619 20231016151002 20231031143852 20231106155351".split()
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/{}/ink-labels/2.4um-volume-20260411134726/20260918/{}.zarr/3/{}"
BLOCK = 128                                                             # 2.5 mm


def letters(pairs):
    net, cols = reader.load(os.path.join(HERE, "readers", "reader.pt")), transcription(os.path.join(HERE, "examples", "PHercParis4.xml"))
    lib, best = Library([(n, np.concatenate(ls)) for n, ls in cols]), {}
    for segment, files in pairs.items():
        spots, pics = {}, [Picture(f, 19.2) for f in files]
        for f in files:
            for h in find.claims(find.find(net, f, lib, 19.2, looks=((1., False),), keep=len(cols))):
                if h["above"] > spots.get(h["index"], (-99,))[0]:
                    spots[h["index"]] = h["above"], h["x"], h["width"]
        for i, (_, x, w) in spots.items():
            r = None if cols[i][0] in SKIP else score.score(net, pics, cols[i][1], [(x, w)] * 2)
            if r and len(r["lines"]) > len(best.get(cols[i][0], [])):
                best[cols[i][0]] = r["lines"]
        print(segment, "read", flush=True)
    rows = [l for ls in best.values() for l in ls]
    known, right = np.array([l["known"] for l in rows]), np.array([l["right"] for l in rows])
    draw = np.random.default_rng(0).integers(0, len(rows), (10000, len(rows)))
    lo, hi = np.percentile(100 * (right[:, 1] - right[:, 0])[draw].sum(1) / known[draw].sum(1), [2.5, 97.5])
    a, b = 100 * right.sum(0) / known.sum()
    print(f"\nLetters read right, {len(best)} columns ({', '.join(best)}), {known.sum()} letters: organisers' picture {a:.1f}%, ours {b:.1f}%: {b - a:+.1f} points ({lo:.1f} to {hi:.1f})")
    for n, ls in best.items():
        print(f"  {n}: {sum(l['known'] for l in ls)} letters, {sum(l['right'][0] for l in ls)} and {sum(l['right'][1] for l in ls)} right")


def label(work, segment, name):
    import zarr
    d = os.path.join(work, "labels", segment, name)
    for f in ("zarr.json", "c/0/0"):
        if not os.path.exists(os.path.join(d, f)):
            os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
            urllib.request.urlretrieve(URL.format(segment, name, f), os.path.join(d, f))
    return zarr.open_array(d, mode="r")[:] > 127


def precision(hist):
    """Average precision and false ink at 80% of the ink, from counts per block and grey level: (..., [ink, no ink], 256), brightest last."""
    c = hist[..., ::-1].cumsum(-1).astype(float)
    recall, p = c[..., 0, :] / c[..., 0, -1:], c[..., 0, :] / np.maximum(c.sum(-2), 1)
    ap = (np.diff(recall, axis=-1, prepend=0) * p).sum(-1)
    k = (recall >= .8).argmax(-1)
    return ap, np.take_along_axis(c[..., 1, :] / c[..., 1, -1:], k[..., None], -1)[..., 0]


def human(pairs, work):
    names, H = ["organisers' picture", "  the same, blurred by 3 pixels", "  the same, blurred by 5 pixels", "ours"], []
    for s in LABELS:
        a, b = (cv2.imread(f, 0) for f in pairs[s])
        there, ink = (a >= 18).astype(np.float32), label(work, s, "inklabels")
        y, x = np.nonzero(label(work, s, "supervision") & (a >= 18))
        block = np.unique(y // BLOCK * 1000 + x // BLOCK, return_inverse=True)[1]
        g = [a.astype(np.float32)] + [cv2.GaussianBlur(a * there, (0, 0), r) / np.maximum(cv2.GaussianBlur(there, (0, 0), r), 1e-3) for r in (3, 5)] + [b.astype(np.float32)]
        H.append(np.stack([np.bincount((block * 2 + 1 - ink[y, x]) * 256 + np.clip(np.round(p[y, x]), 0, 255).astype(int), minlength=(block.max() + 1) * 512).reshape(-1, 2, 256) for p in g], 1))
    H = np.concatenate(H)
    draw = np.random.default_rng(0).multinomial(len(H), np.ones(len(H)) / len(H), 1000)
    ap, false = precision(H.sum(0))
    d = precision(np.einsum("rb,bpcg->rpcg", draw, H))[0]
    print(f"\nHuman ink labels, {len(LABELS)} surfaces, {len(H)} blocks of 2.5 mm")
    for i, n in enumerate(names):
        lo, hi = np.percentile(d[:, 3] - d[:, i], [2.5, 97.5])
        print(f"  {n:32} average precision {ap[i]:.3f}, false ink at 80% of the ink {false[i]:.1%}" + (f"; ours is {ap[3] - ap[i]:+.3f} ({lo:.3f} to {hi:.3f})" if i < 3 else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    found = {os.path.basename(f)[:14]: (os.path.join(sys.argv[1], os.path.basename(f)[:14] + "-2.4um.jpg"), f) for f in sorted(glob.glob(os.path.join(HERE, "data", "clearer", "*.jpg")))}
    human(found, sys.argv[1])
    letters(found)

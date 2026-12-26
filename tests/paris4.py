"""Repeats the PHerc. Paris. 4 numbers of docs/tests.md from public data: which columns are named, and how many letters can be read in the
2.4 um picture, the 1.129 um picture and the two joined.

    python tests/paris4.py work/                    # the 20 surfaces that carry published columns; about 10 minutes
    python tests/paris4.py work/ 20230702185753     # only this one

Needs the stichoi package and the folders data/, examples/ and readers/ next to this one."""
import csv
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from stichoi import fetch, find, reader, score
from stichoi.library import Library, gather, prose, transcription
from stichoi.picture import Picture, blend

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = os.path.join(HERE, "examples", "PHercParis4.xml")
TAUGHT = {"Col -6", "Col -7", "Col -8", "Col -12"}                      # columns that readers/reader.pt was taught on
UM = 19.2
ONE_SCAN = ("20230929220926", "20231005123336", "20231016151002", "20231022170901")     # surfaces with the 2.4 um picture only
URL = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/{0}/ink-detection/downsampled/PHercParis4-{0}-2.4um-0.22m-78keV-"
       "volume-20260411134726-20260417190342-new_canon_autoresearch_recipe-tile256-stride128-ds8.jpg")


def picture(row, work):
    """Files of the 2.4 um, 1.129 um and joined picture of one surface."""
    out = [os.path.join(work, row["segment"] + e) for e in ("-2.4um.jpg", "-1.129um.jpg", "-joined.png")]
    out = out[:1] if not row["picture_1.129um"] else out
    for k, f in zip(("picture_2.4um", "picture_1.129um"), out):
        if not os.path.exists(f):
            urllib.request.urlretrieve(row[k], f + ".part")
            os.replace(f + ".part", f)
    if len(out) > 1 and not os.path.exists(out[2]):
        cv2.imwrite(out[2], blend(cv2.imread(out[0], 0), [cv2.imread(out[1], 0)]))
    return out


def share(rows, i, less=0):
    """Difference in points between picture i and the 2.4 um picture, with its 95% interval over lines."""
    k = np.array([r["known"] for r in rows])
    v = np.array([r["right"] for r in rows]) - less * np.array([r["chance"] for r in rows])
    d, g = v[:, i] - v[:, 0], np.random.default_rng(0).integers(0, len(k), (10000, len(k)))
    lo, hi = np.percentile(100 * d[g].sum(1) / k[g].sum(1), [2.5, 97.5])
    return f"{100 * d.sum() / k.sum():+.1f} points ({lo:.1f} to {hi:.1f})"


def main(work, only):
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(HERE, "data", "both-scans.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not r["segment"].startswith("20260623")]        # those are wide sheets without published columns
    rows += [{"segment": s, "picture_2.4um": URL.format(s), "picture_1.129um": ""} for s in ONE_SCAN]
    rows = [r for r in rows if not only or r["segment"] in only]
    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(lambda r: picture(r, work), rows))
    path = os.path.join(work, "herculaneum.npz")
    if not os.path.exists(path):
        Library(prose(fetch.fetch("herculaneum") + gather([TEXT]))[0]).save(path)
    lib, net = Library.load(path), reader.load(os.path.join(HERE, "readers", "reader.pt"))
    cols = {n: ls for n, ls in transcription(TEXT)}
    named, both, wrong, near = {}, {}, [], {}
    for r, f in zip(rows, files):
        for kind, p in zip(("2.4 um", "joined"), f[::2]):
            for look in find.find(net, p, lib, UM, looks=((1., False),), keep=6):
                for h in look["hits"]:
                    n = h["text"].split(", ")[-1]
                    if n not in cols:
                        near[h["text"]] = max(near.get(h["text"], -99), h["above"])
                        if h["above"] >= find.CLAIM:
                            wrong.append((h["text"], h["above"], r["segment"]))
                        continue
                    if h["above"] > named.get(n, (-99,))[0]:
                        named[n] = h["above"], r["segment"], kind
                    if len(f) > 1 and h["above"] > both.get(n, (find.CLAIM,))[0]:
                        both[n] = h["above"], h["x"], f
        print(r["segment"], "searched", flush=True)
    print("\nColumns of the edition: points above chance (10 are needed)")
    for n in cols:
        q = named.get(n)
        print(f"  {n:8}{'taught' if n in TAUGHT else '':8}" + (f"{q[0]:7.1f}  {q[1]} {q[2]}" if q else "   not among the best places"))
    print("Other texts named:", wrong or "none", "; the best of them:", max(near.items(), key=lambda q: q[1], default=None))
    lines = []
    for n, (_, x, f) in both.items():                                   # columns named on a surface that has both pictures
        if n in TAUGHT:
            continue
        a, b = cv2.imread(f[0], 0), cv2.imread(f[1], 0)
        ums = [UM, UM * a.shape[1] / b.shape[1], UM]
        r = score.score(net, [Picture(p, u) for p, u in zip(f, ums)], cols[n], [(x * UM / u, 3200 * UM / u) for u in ums])
        if r:
            lines += r["lines"]
            print(f"scored {n}: {len(r['lines'])} lines", flush=True)
    if lines:
        k = sum(l["known"] for l in lines)
        print(f"\nLetters read on the columns that were not taught: {len(lines)} lines, {k} letters")
        for i, name in enumerate(("2.4 um", "1.129 um", "joined")):
            print(f"  {name:9} {sum(l['right'][i] for l in lines) / k:6.1%}, by chance {sum(l['chance'][i] for l in lines) / k:6.1%}"
                  + (f", {share(lines, i)}, above chance {share(lines, i, 1)}" if i else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])

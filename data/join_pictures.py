"""Downloads the organisers' 2.4 and 1.129 um ink pictures of PHerc. Paris. 4 and joins them (the brighter value at each pixel).

    python join_pictures.py joined/                 # all segments of both-scans.csv, 10 to 60 MB of downloads each
    python join_pictures.py joined/ 20230702185753  # only this one

Needs the stichoi package. Pixel size of the result: 19.2 um. The pictures are CC BY-NC 4.0 (Vesuvius Challenge)."""
import csv
import os
import sys
import urllib.request

import cv2
import numpy as np

from stichoi.picture import blend


def get(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        a = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 0)
    if a is None:
        raise SystemExit(f"{url}: not a picture")
    return a


if len(sys.argv) < 2:
    raise SystemExit(__doc__)
os.makedirs(sys.argv[1], exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "both-scans.csv"), encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if not sys.argv[2:] or r["segment"] in sys.argv[2:]]
if not rows:
    raise SystemExit("no such segment in both-scans.csv")
for r in rows:
    out = os.path.join(sys.argv[1], r["segment"] + ".png")
    if not os.path.exists(out):
        cv2.imwrite(out, blend(get(r["picture_2.4um"]), [get(r["picture_1.129um"])]))
    print(out, flush=True)

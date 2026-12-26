"""Example: the trusted letters as points in the scan, and a training pair (label, mask) at the size of a surface volume."""
import csv
import os

import cv2

here = os.path.dirname(os.path.abspath(__file__))


def letters(segment=None, sure=True):
    with open(os.path.join(here, "letters.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (segment in (None, r["segment"])) and (not sure or r["sure"] == "1")]


def pair(segment, height, width):
    """Ink label and mask, 0 or 255, at the size (height, width) of the segment's surface volume."""
    return [cv2.resize(cv2.imread(os.path.join(here, d, segment + ".png"), 0), (width, height), interpolation=cv2.INTER_NEAREST) for d in ("inklabels", "masks")]


if __name__ == "__main__":
    r = [q for q in letters() if q["scan_x"]]
    print(len(r), "trusted letters with a place in the scan; the first:", {k: r[0][k] for k in ("segment", "volume", "column", "line", "letter", "scan_x", "scan_y", "scan_z")})
    a, m = pair(r[0]["segment"], 2000, 1000)
    print("label and mask:", a.shape, m.shape, f"{(m > 0).mean():.1%} of the surface labelled")

"""How often letters are set in the wrong place, on practice pages where the true places are known: python tests/error_rate.py READER"""
import sys

from stichoi import align, demo, labels, reader
from stichoi.picture import Picture

if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    sys.exit(__doc__)
net, text = reader.load(sys.argv[1]), demo.lines()
print("rubbed out  pages refused  misplaced, all letters  misplaced, sure letters  misplaced, sure but rubbed out")
for lost in (.3, .45, .6):
    n, refused = dict.fromkeys(("all", "sure", "gone"), (0, 0)), 0
    for seed in range(12):
        ink, true = demo.page(lost, seed)
        pic = Picture(ink, demo.UM)
        placed, m = align.place(net, pic, text, 480, 2900)
        if m["stands"] < align.STANDS or m["firm"] < align.needed(m):
            refused += 1
            continue
        labels.verify(ink, placed, *labels.scribe([(ink, placed)]))
        true = {(i, j): (x, gone) for i, j, x, gone in true}
        for r in placed:
            for l in r["letters"]:
                x, gone = true[r["line"], l["index"]]
                bad = abs(l["x"] - x) > 75                              # half a letter
                for k, counts in (("all", True), ("sure", l["sure"]), ("gone", l["sure"] and gone)):
                    if counts:
                        n[k] = n[k][0] + bad, n[k][1] + 1
    print(f"{lost:.0%}".ljust(12) + f"{refused} of 12".ljust(15) + "".join(f"{a} of {b} ({a / max(b, 1):.1%})".ljust(25) for a, b in n.values()))

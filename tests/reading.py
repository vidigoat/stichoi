"""Repeats the test of `stichoi read` in docs/tests.md: what it shows without knowing the text, compared with the open edition.

    python tests/paris4.py work/        # downloads the pictures
    python tests/reading.py work/       # about 5 minutes; joined pictures where paris4.py made one
    python tests/reading.py work/ single  # the same on the 2.4 um pictures alone
    python tests/reading.py work/ sharp   # the 2.4 um pictures sharpened first, then joined; takes the sharpened ones from data/sharpened/
    python tests/reading.py work/ anew    # the same, but sharpens them itself: half an hour more, about 100 GB of downloads, not kept

Whole columns are compared: every letter that the editors read counts, whether its line is clear or not, and a letter shown in the column but on none
of its lines counts as wrong. `stichoi label` says which row carries which line; lines it could not place are counted in from their neighbours.
A column that `label` cannot place cannot be compared; those are named at the end. Columns -2, -5 and -13 were used to tune the reading and are listed apart."""
import glob
import os
import sys

import cv2
import numpy as np

from stichoi import align, draft, find, reader, sharpen
from stichoi.library import Library, transcription
from stichoi.picture import Picture, blend
from stichoi.reader import FRAME

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# for each surface an ink model that was not taught on the columns there that the letter reader does not know
MODEL = {"20231016151002": "C", "20231007101619": "C", "20230929220926": "C", "20231022170901": "B", "20231031143852": "B", "20231106155351": "B",
         "20231221180251": "B", "20230702185753": "A", "20231005123336": "A"}
TAUGHT, TUNED = {"Col -6", "Col -7", "Col -8", "Col -12"}, {"Col -2", "Col -5", "Col -13"}


def compare(a, b):
    """For each letter of the draft `b`: 1 right, 0 wrong or too much, -1 opposite a letter the editors do not read; fewest edits."""
    n, m, free = len(a), len(b), a == 24
    d = np.zeros((n + 1, m + 1))
    d[0], d[1:, 0] = np.arange(m + 1), np.cumsum(~free)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (a[i - 1] != b[j - 1] and not free[i - 1]), d[i - 1, j] + (not free[i - 1]), d[i, j - 1] + 1)
    out, i, j = np.zeros(m, int), n, m
    while j:
        if i and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1] and not free[i - 1]):
            i, j = i - 1, j - 1
            out[j] = -1 if free[i] else a[i] == b[j]
        elif i and d[i, j] == d[i - 1, j] + (not free[i - 1]):
            i -= 1
        else:
            j -= 1
    return out


def apart(placed, ys):
    """Distance between two lines of the edition, from the rows that carry them."""
    at = {r["row"]: r["line"] for r in placed}
    done = sorted(at, key=lambda n: ys[n])
    return np.median([(ys[b] - ys[a]) / (at[b] - at[a]) for a, b in zip(done, done[1:])])


def rows_of(placed, count, ys):
    """Which line of the edition each row of writing carries: {row: line}. Rows that were not placed are counted in between or beside the placed ones."""
    at = {r["row"]: r["line"] for r in placed}
    done, step = sorted(at, key=lambda n: ys[n]), apart(placed, ys)
    for n, y in ys.items():
        if n in at:
            continue
        near = min(done, key=lambda q: abs(ys[q] - y))
        line = at[near] + int(round((y - ys[near]) / step))
        if 0 <= line < count and line not in at.values() and abs((y - ys[near]) / step - round((y - ys[near]) / step)) < .35:
            at[n] = line
        elif at[done[0]] <= line <= at[done[-1]]:
            at[n] = None                                                # between the lines: whatever is shown there is wrong
    return at


def column(net, f, pic, lines, name, text, x, width, got):
    """None if the column does not stand, or: for each line (known letters, [(1 right or 0 wrong, probability)], whether label places the line firmly);
    the number of firm lines; the probabilities of letters shown above or below the edition's lines, and of those opposite a letter the editors do not read."""
    placed, m = align.place(net, pic, text, x, width, lines=lines)
    if m["stands"] < align.STANDS or m["firm"] < align.needed(m):
        return None
    xs = np.array([l["x"] for r in placed if r["firm"] for l in r["letters"]]) * pic.scale
    a, b = xs.min() - 60, xs.max() + 60
    mid = (a + b) / 2
    carried = {r["row"] for r in placed}                                  # a short line may end before the middle of the column
    at = rows_of(placed, len(text), {n: float(l.at(min(max(mid, l.x0), l.x0 + len(l.y) - 1))) for n, l in enumerate(lines) if l.x0 <= mid < l.x0 + len(l.y) or n in carried})
    firm, out, beside = {r["line"] for r in placed if r["firm"]}, [], []
    shown = {}
    for r in got:
        shown.setdefault(r["row"], []).extend((u, c, p) for u, _, c, p in r["letters"] if a <= u <= b)
    held, wrong = {}, []
    for n, q in shown.items():                                          # every letter shown inside the column's width goes somewhere
        if n in at:
            if at[n] is None:
                wrong.append(q)
            else:
                held.setdefault(at[n], []).extend(q)
        elif q:
            u = float(np.median([x for x, *_ in q]))
            y, near = float(lines[n].at(u)), {r["row"]: float(lines[r["row"]].at(u)) for r in placed}
            k = min(near, key=lambda i: abs(near[i] - y))
            place = {r["row"]: r["line"] for r in placed}[k] + (y - near[k]) / apart(placed, {i: float(lines[i].at(u)) for i in near})
            if not -.5 <= place <= len(text) - .5:
                beside.append(q)                                        # above the first or below the last line of the edition
            elif abs(place - round(place)) < .35:
                held.setdefault(int(round(place)), []).extend(q)        # a piece of a line that another row carries
            else:
                wrong.append(q)
    unread = []
    for k, line in enumerate(text):
        q = sorted(held.get(k, []))
        right = compare(line, np.array([c for _, c, _ in q], int)) if q else []
        out.append((int((line < 24).sum()), [(v, p) for v, (*_, p) in zip(right, q) if v >= 0], k in firm))
        unread += [p for v, (*_, p) in zip(right, q) if v < 0]
    out += [(0, [(0, p) for *_, p in q], False) for q in wrong]
    return out, m["firm"], [p for q in beside for *_, p in q], unread


def say(title, rows):
    known = sum(r[0] for r in rows)
    print(f"{title}: {known} known letters")
    draw = np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))
    for least in (draft.SHOWN, draft.FIRM):
        n = np.array([sum(p >= least for _, p in q) for _, q, _ in rows])
        y = np.array([sum(v for v, p in q if p >= least) for _, q, _ in rows])
        if n.sum():
            lo, hi = np.percentile(y[draw].sum(1) / np.maximum(n[draw].sum(1), 1), [2.5, 97.5])
            print(f"  probability {least:g} or more: {n.sum() / known:.1%} shown, {y.sum() / n.sum():.1%} of them right ({lo:.1%} to {hi:.1%})")


def sharp(f, anew):
    """The surface's 2.4 um picture sharpened and joined with the 1.129 um one, and only sharpened."""
    segment, other = os.path.basename(f)[:14], f.replace("-2.4um.jpg", "-1.129um.jpg")
    out, half = f.replace("-2.4um.jpg", "-full.png"), f.replace("-2.4um.jpg", "-sharpened.png")
    if segment not in MODEL:                                            # only columns that the reader was taught on
        return f, f
    if not anew:
        half = os.path.join(HERE, "data", "sharpened", segment + ".jpg")
    elif not os.path.exists(half):
        nets = sharpen.load(os.path.join(HERE, "readers", "ink-columns.pt"), [MODEL[segment]])
        cv2.imwrite(half, sharpen.sharpen(nets, sharpen.Layers(sharpen.URL.format(segment)), cv2.imread(f, 0), log=lambda s: None))
    if not os.path.exists(other):
        return half, half
    cv2.imwrite(out, blend(cv2.imread(half, 0), [cv2.imread(other, 0)]))
    return out, half


def main(work, kind="joined"):
    net = reader.load(os.path.join(HERE, "readers", "reader.pt"))
    cols = transcription(os.path.join(HERE, "examples", "PHercParis4.xml"))
    lib = Library([(n, np.concatenate(ls)) for n, ls in cols])
    path, best, named = os.path.join(work, "herculaneum.npz"), {}, {}
    papyri = Library.load(path) if kind in ("sharp", "anew") and os.path.exists(path) else None
    for f in sorted(glob.glob(os.path.join(work, "2023*-2.4um.jpg"))):
        f, half = sharp(f, kind == "anew") if kind in ("sharp", "anew") else (f, f)
        f = f if kind in ("sharp", "anew") else f.replace("-2.4um.jpg", "-joined.png") if kind == "joined" and os.path.exists(f.replace("-2.4um.jpg", "-joined.png")) else f
        pic = Picture(f, 19.2)
        lines, got = reader.read(net, pic), draft.draft(net, pic)
        for h in find.claims(find.find(net, f, lib, 19.2, looks=((1., False),), keep=len(cols))):
            name, text = cols[h["index"]]
            if name not in TAUGHT:
                r = column(net, f, pic, lines, name, text, h["x"], h["width"], got)
                if r and r[1] > best.get(name, (0, 0))[1]:              # a column on two surfaces counts once, where more of its lines stand firmly
                    best[name] = r
        for g in {f, half} if papyri else ():                           # search the joined picture and the 2.4 um one, as paris4.py does
            for h in find.find(net, g, papyri, 19.2, looks=((1., False),), keep=6)[0]["hits"]:
                named[h["text"].split(", ")[-1]] = max(named.get(h["text"].split(", ")[-1], -99), h["above"])
        print(os.path.basename(f), "read", flush=True)
    for title, names in (("columns not used for teaching or tuning", [n for n in best if n not in TUNED]), ("columns used for tuning", [n for n in best if n in TUNED])):
        rows = [r for n in names for r in best[n][0]]
        say(f"\n{title}, {', '.join(names)}, whole columns", rows)
        beside, unread = (sum(p >= draft.SHOWN for n in names for p in best[n][k]) for k in (2, 3))
        print(f"  not counted: {unread} shown where the editors read no letter, {beside} above the first or below the last line of the edition")
        for n in names:
            q = [v for r in best[n][0] for v, p in r[1] if p >= draft.SHOWN]
            print(f"  {n}: {sum(r[0] for r in best[n][0])} known, {len(q)} shown, {sum(q)} right")
        say("  only the lines that label places firmly", [r for r in rows if r[2]])
    lost = [(n, int(sum((t < 24).sum() for t in text))) for n, text in cols if n not in best and n not in TAUGHT]
    print("\nnot placed, so not compared: " + ", ".join(f"{n} ({k} known letters)" for n, k in lost))

    if papyri:
        cs = {n for n, _ in cols}
        print("\nnamed among the Herculaneum papyri (10 above chance are needed): " + ", ".join(f"{n} {v:.1f}" for n, v in sorted(named.items(), key=lambda q: -q[1]) if n in cs and v >= find.CLAIM))
        print("best other text:", max(((v, n) for n, v in named.items() if n not in cs), default=None))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:3])

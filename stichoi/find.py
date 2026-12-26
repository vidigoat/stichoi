"""Finding the text: every window of consecutive lines asks the library, and the library written backwards says what chance gives."""
import numpy as np

from .library import Greek
from .reader import FRAME, evidence, read
from .picture import Picture

LINE_UM = 5760.                                                         # usual distance between lines, 300 pixels of 19.2 micrometres
STEP_UM = 7680.
WIDTHS_UM = (44160., 61440.)                                            # a column of writing with its margin
LOOKS = ((1., False), (1.2, False), (1., True))                         # zoom and mirroring tried on each picture
ENOUGH = 200_000                                                        # letters a library needs to show what Greek looks like
READS = 7.                                                              # Greek points of a stretch that can be read; mirrored pictures stay below 5
CLAIM = 10.                                                             # points above the picture's own chance level


def _pieces(rows, size=9):
    return [np.array(x) for x in np.array_split(np.array(rows), max(1, round(len(rows) / size)))]


def windows(lines, picture_width, width, step, pitch):
    """(x, evidence pieces, letters missing before each, height of each) for windows across the picture. Reading-scale pixels."""
    for x in range(0, picture_width - width // 2, step):
        cut = []
        for l in lines:
            i = (x - l.x0) // FRAME
            a, b = max(0, i), min(len(l.p), i + width // FRAME)
            if b - a >= width // 8:
                cut.append((l.at(x + width // 2), l.p[a:b]))
        cut.sort(key=lambda z: z[0])
        pieces, gaps, ys, last = [], [], [], None
        for y, p in cut:
            r, _, _ = evidence(p)
            if sum(1 for q in r if q.any()) < 4:
                continue
            missing = 0 if last is None else max(0, round((y - last) / pitch) - 1) * 17
            last = y
            for k, s in enumerate(_pieces(r)):
                pieces.append(s)
                gaps.append(min(missing, 60) if k == 0 else 0)
                ys.append(y)
        if len(pieces) > 4:
            yield x, pieces, gaps, ys


def find(net, source, library, um=None, looks=LOOKS, keep=4, lines=None):
    """Search one picture. For each look returns a dict with `chance` (the best score of the library written backwards) and `hits`,
    the best place per text: score, above (points above chance), text, end (letter), x, y (on the picture as given), width."""
    out, greek = [], Greek(library)
    for zoom, mirrored in looks:
        pic = Picture(source, um, zoom, mirrored)
        got = read(net, pic) if lines is None else lines
        k = 1 / pic.um * pic.scale                                      # reading pixels per micrometre
        hits, chance = [], []
        for w in WIDTHS_UM:
            for x, pieces, gaps, ys in windows(got, pic.a.shape[1], int(w * k), int(STEP_UM * k), LINE_UM * k):
                f, b = library.search(pieces, gaps)
                chance.append(float(b[0]))
                score, i, at, last = library.within(int(f[1]), pieces, gaps)
                score, last = (float(f[0]), f[2]) if score is None else (score, last)
                fx, fy = pic.to_full(x, ys[last])
                hits.append(dict(greek=round(greek(pieces), 1) if greek.known >= ENOUGH else None, score=round(score, 1), text=library.names[i], index=i, end=at, x=int(fx), y=int(fy), width=int(w / pic.um)))
        hits.sort(key=lambda h: -h["score"])
        best = {}
        for h in hits:
            best.setdefault(h["index"], h)
        c = max(chance, default=0.)
        top = [dict(h, above=round(h["score"] - c, 1)) for h in list(best.values())[:keep]]
        out.append(dict(greek=[h["greek"] for h in hits], zoom=zoom, mirrored=mirrored, lines=len(got), windows=len(hits), chance=round(c, 1), hits=top))
    return out


def claims(results, least=CLAIM):
    """The texts that stand `least` points or more above their picture's chance level, best look only."""
    best = {}
    for r in results:
        for h in r["hits"]:
            if h["above"] >= least and h["above"] > best.get(h["index"], {"above": -1e9})["above"]:
                best[h["index"]] = dict(h, chance=r["chance"], zoom=r["zoom"], mirrored=r["mirrored"])
    return sorted(best.values(), key=lambda h: -h["above"])

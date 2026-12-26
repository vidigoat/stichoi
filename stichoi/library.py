"""The texts to search in, as one long array of letters, and the same texts written backwards to measure chance."""
import bisect
import glob
import json
import os

import numba as nb
import numpy as np

from .alphabet import UNKNOWN, encode, transcribed

SPACER = 12                                                             # unknown letters between two texts


def _codes(a):
    """Three letters at a time as one number, so that a table lookup scores three letters at once."""
    c = a[:-2].astype(np.uint16) * 625 + a[1:-1].astype(np.uint16) * 25 + a[2:]
    return np.concatenate([c, np.full(400, 15624, np.uint16)])


def prose(texts, window=200, step=100, far=5.):
    """Blanks number tables, the letters of diagrams and the like, which are not Greek prose and match faint letters by chance: every window whose
    letter pairs are `far` standard deviations rarer than usual in these texts. Returns the texts and the number of letters blanked."""
    pairs = np.zeros(625, np.int64)
    for _, a in texts:
        pairs += np.bincount(a[:-1].astype(np.int64) * 25 + a[1:], minlength=625)
    n = pairs.reshape(25, 25)[:24, :24] + 1.
    log = np.zeros((25, 25))
    log[:24, :24] = np.log(n / n.sum(1, keepdims=True))
    means = []
    for _, a in texts:
        s = np.arange(0, max(len(a) - window, 0) + 1, step)
        known = np.concatenate([[0], np.cumsum((a[:-1] < 24) & (a[1:] < 24))])
        total = np.concatenate([[0.], np.cumsum(log[a[:-1], a[1:]])])
        e = np.minimum(s + window, len(a) - 1)
        k = known[e] - known[s]
        means.append((s, np.where(k >= 50, (total[e] - total[s]) / np.maximum(k, 1), np.nan)))
    every = np.concatenate([m for _, m in means])
    if not np.isfinite(every).any():
        return texts, 0
    mid = np.nanmedian(every)
    low, out, lost = mid - far * 1.4826 * np.nanmedian(np.abs(every - mid)), [], 0
    for (name, a), (s, m) in zip(texts, means):
        bad = s[np.nan_to_num(m, nan=np.inf) < low]
        if len(bad):
            b = a.copy()
            for i in bad:
                b[i:i + window] = UNKNOWN
            lost += int((b != a).sum())
            a = b
        out.append((name, a))
    return out, lost


class Library:
    def __init__(self, texts):
        """`texts`: list of (name, letters)."""
        self.names, self.starts, parts, at = [], [], [], 0
        for name, a in texts:
            a = np.asarray(a, np.uint8)
            if not len(a):
                continue
            self.names.append(name)
            self.starts.append(at)
            parts += [a, np.full(SPACER, UNKNOWN, np.uint8)]
            at += len(a) + SPACER
        if not parts:
            raise ValueError("the library holds no Greek text")
        self.letters = np.concatenate(parts)
        self._forward, self._backward = _codes(self.letters), _codes(self.letters[::-1])

    def __len__(self):
        return len(self.letters)

    def place(self, p):
        """(index of the text, letter position in it)"""
        i = bisect.bisect_right(self.starts, p) - 1
        return i, int(p) - self.starts[i]

    def text(self, i):
        end = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.letters)
        return self.letters[self.starts[i]:end - SPACER]

    def search(self, pieces, gaps, slop=2, penalty=.35):
        """Best place for consecutive pieces of evidence. `gaps`: letters missing before each piece.
        Returns (score, last letter, last piece) in the library and the same for the library written backwards."""
        table, off = _tables(pieces)
        n = np.array([len(p) for p in pieces])
        g = np.array(gaps)
        return tuple(_run(c, table, off, n, g, len(self.letters), slop, penalty) for c in (self._forward, self._backward))

    def within(self, end, pieces, gaps, **k):
        """Name the text of a match that ends at letter `end`. A long match can run over the border between two texts; then each text it touches
        is searched alone and the best one counts. Returns (score or None if nothing was searched again, text, letter in it, piece)."""
        i, at = self.place(end)
        first, _ = self.place(max(0, end - sum(map(len, pieces)) - sum(gaps)))
        if first == i:
            return None, i, at, None
        best = None
        for j in range(first, i + 1):
            f, _ = Library([("", self.text(j))]).search(pieces, gaps, **k)
            if best is None or f[0] > best[0]:
                best = float(f[0]), j, int(f[1]), int(f[2])
        return best

    def save(self, path):
        with open(path, "wb") as f:
            np.savez_compressed(f, letters=self.letters, starts=np.array(self.starts), names=np.array(json.dumps(self.names, ensure_ascii=False)))

    @classmethod
    def load(cls, path):
        try:
            d = np.load(path, allow_pickle=False)
            d["letters"]
        except FileNotFoundError:
            raise
        except Exception:
            raise ValueError(f"{path}: not a library; make one with `stichoi library`") from None
        a, s, names = d["letters"], list(map(int, d["starts"])), json.loads(str(d["names"]))
        e = s[1:] + [len(a)]
        return cls([(n, a[i:j - SPACER]) for n, i, j in zip(names, s, e)])


@nb.njit(fastmath=True, cache=True)
def _look(cur, t, c):
    for i in range(len(cur)):
        cur[i] += t[c[i]]


@nb.njit(fastmath=True, cache=True)
def _larger(m, p, w):
    for i in range(len(m)):
        v = p[i] - w
        m[i] = v if v > m[i] else m[i]


@nb.njit(fastmath=True, cache=True)
def _run(codes, table, off, lens, gap, n, slop, penalty):
    """score[p] = evidence for the piece ending the match when it starts at p + the best earlier match that ends near p.
    Worked in blocks that fit the processor's cache."""
    pad, block = 512, 16384
    prev, cur = np.zeros(n + 2 * pad, np.float32), np.zeros(n + 2 * pad, np.float32)
    v, m = np.zeros(block, np.float32), np.zeros(block, np.float32)
    best, where, piece = np.float32(0), 0, 0
    for s in range(len(lens)):
        step = (lens[s - 1] if s else 0) + gap[s]
        reach = min(slop + gap[s] // 6, 8)
        for lo in range(0, n, block):
            hi = min(n, lo + block)
            k_ = hi - lo
            v[:] = 0
            m[:] = 0
            for k in range(off[s], off[s + 1]):
                _look(v[:k_], table[k], codes[lo + 3 * (k - off[s]):hi + 3 * (k - off[s])])
            if s:
                for d in range(-reach, reach + 1):
                    _larger(m[:k_], prev[pad + lo - step + d:pad + hi - step + d], np.float32(penalty * abs(d)))
            for p in range(k_):
                z = v[p] + m[p]
                cur[pad + lo + p] = z
                if z > best:
                    best, where, piece = z, lo + p, s
        prev, cur = cur, prev
    return best, where, piece


def _tables(pieces):
    t, off = [], [0]
    for w in pieces:
        w = np.asarray(w, np.float32)
        if len(w) % 3:
            w = np.vstack([w, np.zeros((3 - len(w) % 3, 25), np.float32)])
        for i in range(0, len(w), 3):
            t.append((w[i][:, None, None] + w[i + 1][None, :, None] + w[i + 2][None, None, :]).reshape(-1))
        off.append(len(t))
    return np.array(t, np.float32), np.array(off)


# ---- reading texts from files

_SKIP = {"note", "app_rdg", "rdg", "head", "bibl", "speaker", "figDesc", "orig", "sic", "teiHeader"}


def _walk(e, out):
    if not isinstance(e.tag, str):
        out.append(e.tail or "")
        return
    t = e.tag.rsplit("}", 1)[-1]
    if t == "gap":
        out.append("\x01")
    elif t not in _SKIP:
        out.append(e.text or "")
        for c in e:
            _walk(c, out)
    out.append(e.tail or "")


def epidoc(data):
    """(title, letters) of a TEI or EpiDoc file, or None if it has no Greek."""
    from lxml import etree
    r = etree.fromstring(data, etree.XMLParser(recover=True, load_dtd=False, no_network=True, resolve_entities=False, huge_tree=True))
    if r is None:
        return None
    body = next(r.iter("{*}text"), None)
    if body is None:
        return None
    say = lambda e: " ".join("".join(e.itertext()).split()) if e is not None else ""
    title = ", ".join(x for x in (say(r.find(".//{*}titleStmt/{*}author")), say(r.find(".//{*}titleStmt/{*}title"))) if x)
    parts = [d for d in body.iter("{*}div") if d.get("type") == "edition"] or [body]
    out = []
    for d in parts:
        for h in list(d):
            _walk(h, out)
    a = encode("".join(out))
    return (title, a) if (a < 24).sum() >= 15 else None


def _lines(e, lines, lost=False):
    """Writes the letters of an EpiDoc element line by line: restored letters and gaps are unknown, of several readings the editor's first counts."""
    if not isinstance(e.tag, str):
        return
    t = e.tag.rsplit("}", 1)[-1]
    if t == "lb":
        lines.append([])
    elif t == "gap":
        n = int(e.get("quantity") or 1)
        if e.get("unit") == "line":
            lines += [[] for _ in range(n if e.get("quantity") else 0)]
        elif lines:
            lines[-1] += [UNKNOWN] * n
    elif t not in _SKIP and t != "del":
        lost = lost or t == "supplied"
        for text, c in [(e.text, None)] + [(c.tail, c) for c in e]:
            if c is not None:
                _lines(c, lines, lost)
            if text and lines:
                lines[-1] += [UNKNOWN if lost else i for i in encode(text)]


def _columns(path):
    from lxml import etree
    r = etree.parse(path, etree.XMLParser(load_dtd=False, no_network=True, resolve_entities=False, huge_tree=True)).getroot()
    out = []
    for d in r.iter("{*}div"):
        ab = [c for c in d if isinstance(c.tag, str) and c.tag.endswith("}ab")]
        if ab:
            head, lines = d.find("{*}head"), []
            for x in ab:
                _lines(x, lines)
            name = " ".join("".join(head.itertext()).split()) if head is not None else d.get("n") or str(len(out) + 1)
            out.append((name, [np.array(l, np.uint8) for l in lines]))
    return out


def _trimmed(cols):
    """Without the empty lines above and below; empty lines inside a column are lost lines."""
    for _, ls in cols:
        while ls and not len(ls[-1]):
            ls.pop()
        while ls and not len(ls[0]):
            ls.pop(0)
    return [(n, ls) for n, ls in cols if any((x < 24).any() for x in ls)]


def transcription(path):
    """Lines of an EpiDoc file (.xml), or of a plain text file in editor's marks, where a line `# name` starts a new column.
    Returns [(name, [letters per line])]."""
    if path.lower().endswith(".xml"):
        return _trimmed(_columns(path))
    cols, lost = [], False
    try:
        with open(path, encoding="utf-8-sig") as f:
            every = f.read().splitlines()
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text; save it as UTF-8") from None
    for i, l in enumerate(every):
        if l.startswith("#"):
            cols.append((l[1:].strip(), []))
            lost = False
            continue
        if not cols:
            cols.append((os.path.splitext(os.path.basename(path))[0], []))
        cols[-1][1].append(transcribed(l, lost))
        if l.rfind("[") > l.rfind("]") or lost and "]" not in l:    # a restoration left open: does it end further down?
            rest = "".join(every[i + 1:]).split("#")[0]
            lost = "]" in rest and "[" not in rest[:rest.index("]")]
        else:
            lost = False
    return _trimmed(cols)


def gather(paths, log=print):
    """Texts from .npz libraries, .xml (TEI, EpiDoc), .txt files and folders of them."""
    out = []
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        for f in sorted(glob.glob(p + "/**/*", recursive=True)) if os.path.isdir(p) else [p]:
            name = os.path.basename(f)
            if f.endswith(".npz"):
                l = Library.load(f)
                out += [(n, l.text(i)) for i, n in enumerate(l.names)]
            elif f.endswith(".xml"):
                with open(f, "rb") as h:
                    r = epidoc(h.read())
                cols = transcription(f) if r else []
                if len(cols) > 1 and all(n.lower().startswith("col") for n, _ in cols):     # a scroll edited column by column: say which column
                    out += [(f"{r[0]}, {n}", np.concatenate(ls)) for n, ls in cols]
                elif r:
                    out.append((f"{r[0]} [{name[:-4]}]", r[1]))
                elif log:
                    log(f"{name}: no Greek text, left out")
            elif f.endswith(".txt"):
                out += [(n, np.concatenate(ls)) for n, ls in transcription(f)]
    return out


# ---- does it read like Greek at all?

@nb.njit(fastmath=True, cache=True)
def _along(e, p, bg):
    """Log probability of letter evidence e (steps x 24) under a language where p[i, j, k] follows letters i, j with k."""
    a, s = np.outer(bg, bg), 0.
    for r in range(len(e)):
        b = np.zeros((24, 24))
        for i in range(24):
            for j in range(24):
                if a[i, j] > 1e-12:
                    for k in range(24):
                        b[j, k] += a[i, j] * p[i, j, k] * e[r, k]
        z = b.sum()
        s += np.log(z)
        a = b / z
    return s


class Greek:
    """How much more the guessed letters look like the library's language read forwards than read backwards. Needs no text to match, so it tells whether
    a place can be read at all."""

    def __init__(self, library):
        a = library.letters
        a, b, c = a[:-2], a[1:-1], a[2:]
        k = (a < 24) & (b < 24) & (c < 24)
        self.known = int(k.sum())
        n = np.bincount(a[k].astype(np.int64) * 576 + b[k].astype(np.int64) * 24 + c[k], minlength=13824).reshape(24, 24, 24) + .05
        self.on, back = n / n.sum(2, keepdims=True), n.transpose(2, 1, 0)
        self.back, self.bg = back / back.sum(2, keepdims=True), n.sum((0, 1)) / n.sum()

    def __call__(self, pieces):
        return sum(_along(e, self.on, self.bg) - _along(e, self.back, self.bg) for e in (np.exp(np.asarray(q, float)[:, :24] / .7) for q in pieces if len(q) >= 6))

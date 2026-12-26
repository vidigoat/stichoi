# builds fonts.npz: letter pictures from free Google Fonts families with Greek (OFL / Apache / UFL), and fonts.csv with names and licences
import glob, os, csv, numpy as np, pickle, hashlib
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

AL = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
# shapes a papyrus hand uses: round sigma and epsilon, omega like the small letter, also some small-letter shapes
ALT = {
    "Σ": ["Ϲ", "C"],
    "Ε": ["Ε", "Є", "ϵ"],
    "Ω": ["ω"],
    "Α": ["Α"],
    "Μ": ["Μ"],
    "Ξ": ["Ξ"],
    "Υ": ["Υ", "Y"],
    "Ζ": ["Ζ"],
    "Φ": ["Φ"],
    "Θ": ["Θ"],
}
S = 48


def shot(F, c):
    b = F.getbbox(c)
    w, h = b[2] - b[0], b[3] - b[1]
    if w < 3 or h < 3:
        return None
    im = Image.new("L", (w + 4, h + 4), 0)
    ImageDraw.Draw(im).text((2 - b[0], 2 - b[1]), c, font=F, fill=255)
    a = np.array(im)
    ys, xs = np.where(a > 60)
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if len(ys) else None


G = []
rows = []
seen = set()
for md in sorted(glob.glob("../gf/*/*/METADATA.pb")):
    d = os.path.dirname(md)
    tt = sorted(glob.glob(d + "/*.ttf"))
    if not tt:
        continue
    t = open(md, encoding="utf8").read()
    fam = t.split('name: "')[1].split('"')[0]
    lic = t.split('license: "')[1].split('"')[0]
    k = 0
    for f in tt:
        f0 = TTFont(f, lazy=True)
        cm = f0.getBestCmap()
        if not all(ord(c) in cm for c in AL):
            continue
        var = "fvar" in f0
        for wt in ([None] if not var else ["lo", "mid", "hi"]):
            F = ImageFont.truetype(f, S)
            if var:
                try:
                    ax = F.get_variation_axes()
                    F.set_variation_by_axes(
                        [
                            (
                                (a["minimum"] if wt == "lo" else a["maximum"] if wt == "hi" else a["default"])
                                if b"eight" in a.get("name", b"")
                                else a["default"]
                            )
                            for a in ax
                        ]
                    )
                except Exception:
                    if wt != "mid":
                        continue
            g = {}
            for i, c in enumerate(AL):
                o = [shot(F, q) for q in ALT.get(c, [c]) if ord(q) in cm]
                o = [x for x in o if x is not None]
                if o:
                    g[i] = o
            if len(g) < 24:
                continue
            H = g[13][0].shape[0]  # height of Xi as the capital height
            h = hashlib.md5(b"".join(x[0].tobytes() for x in g.values())).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            G.append((fam, H, g))
            k += 1
        if k >= 8:
            break
    if k:
        rows.append((fam, lic, k, d[6:]))
pickle.dump(G, open("fontglyphs.pkl", "wb"))
csv.writer(open("fonts.csv", "w")).writerows([("family", "licence", "styles used", "folder in github.com/google/fonts")] + rows)
from collections import Counter

print(len(G), len(rows), Counter(r[1] for r in rows))

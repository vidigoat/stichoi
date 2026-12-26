"""A practice page: a passage of Epicurus drawn with a font of this computer and damaged on purpose, to try every step without any scroll data."""
import os

import cv2
import numpy as np

from .alphabet import decode, encode
from .teach import Fonts, _rough

# Letter to Menoeceus 122 (H. Usener, Epicurea, 1887; public domain)
TEXT = """Μήτε νέος τις ὢν μελλέτω φιλοσοφεῖν, μήτε γέρων ὑπάρχων κοπιάτω φιλοσοφῶν· οὔτε γὰρ ἄωρος οὐδείς ἐστιν οὔτε πάρωρος πρὸς τὸ κατὰ
ψυχὴν ὑγιαῖνον. ὁ δὲ λέγων ἢ μήπω τοῦ φιλοσοφεῖν ὑπάρχειν ὥραν ἢ παρεληλυθέναι τὴν ὥραν, ὅμοιός ἐστιν τῷ λέγοντι πρὸς εὐδαιμονίαν ἢ μὴ
παρεῖναι τὴν ὥραν ἢ μηκέτι εἶναι."""
UM = 19.2


def lines(width=18):
    a = encode(TEXT)
    return [a[i:i + width] for i in range(0, len(a) - width // 2, width)]


def page(lost=.3, seed=0):
    """Ink picture with 19.2 micrometres per pixel, and for each letter (line, letter, x, whether it was rubbed out)."""
    rng, fonts = np.random.default_rng(seed), Fonts()
    if not fonts.fonts:
        raise ValueError("no font with Greek letters found on this computer; install one, for example DejaVu Sans")
    serif = [i for i, f in enumerate(fonts.fonts) if "erif" in " ".join(f.getname()) and "Regular" in " ".join(f.getname()) + " Regular"]
    k = serif[0] if serif else 0
    fonts.fonts = fonts.fonts[k:k + 1]
    rows = lines()
    im, true = np.zeros((75 * len(rows) + 90, 1000), np.float32), []
    for n, g in enumerate(rows):
        x = 130 + rng.normal(0, 3)
        for i, c in enumerate(g):
            q = cv2.resize(fonts.glyph(rng, c), None, fx=1.35, fy=1.35, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            q = q[:, :44]
            out = rng.random() < lost
            true.append((n, i, 4 * (x + q.shape[1] / 2), out))
            if not out:
                y = int(75 * n + 95 - q.shape[0] + rng.normal(0, 1))
                im[y:y + q.shape[0], int(x):int(x) + q.shape[1]] = np.maximum(im[y:y + q.shape[0], int(x):int(x) + q.shape[1]], q)
            x += 38 + rng.normal(0, 2)
    im = np.vstack([_rough(rng, im[i:i + 75]) for i in range(0, len(im), 75)])
    return cv2.resize((36 + 199 * im).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), true


def write(folder):
    os.makedirs(folder, exist_ok=True)
    a, true = page()
    p, t = os.path.join(folder, "page.png"), os.path.join(folder, "epicurus.txt")
    cv2.imwrite(p, a)
    with open(t, "w", encoding="utf-8") as f:
        f.write("# Epicurus, Letter to Menoeceus 122\n" + "\n".join(decode(g) for g in lines()) + "\n")
    return p, t, sum(r[3] for r in true), sum(map(len, lines()))

import re, glob, unicodedata, numpy as np, json, sys
from lxml import etree
from multiprocessing import Pool

D = "../dl/"
AL = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
IX = {c: i for i, c in enumerate(AL)}
IX["Ϲ"] = IX["Σ"]


def norm(t):
    o = []
    for c in unicodedata.normalize("NFD", t):
        if c == "\u0345":
            continue  # iota subscript: scribes write it or not; dropped
        i = IX.get(c.upper()[:1])
        if i is not None:
            o.append(i)
        elif c == "\x01":
            o.append(24)
    return np.array(o, np.uint8)


P = etree.XMLParser(recover=True, load_dtd=False, no_network=True, resolve_entities=False, huge_tree=True)
SK = {"note", "app_rdg", "rdg", "head", "bibl", "speaker", "figDesc", "orig", "sic", "reg_x", "teiHeader", "del_x"}


def walk(e, out):
    if not isinstance(e.tag, str):
        out.append(e.tail or "")
        return
    t = etree.QName(e).localname
    if t in ("gap",):
        out.append("\x01")
    elif t not in SK:
        out.append(e.text or "")
        for c in e:
            walk(c, out)
    out.append(e.tail or "")


def do(f):
    try:
        r = etree.parse(f, P).getroot()
    except Exception:
        return None
    b = [x for x in r.iter("{*}text")]
    ti = r.find(".//{*}titleStmt/{*}title")
    ti = " ".join("".join(ti.itertext()).split()) if ti is not None else ""
    au = r.find(".//{*}titleStmt/{*}author")
    au = "".join(au.itertext()).strip() if au is not None else ""
    if not b:
        return None
    if "dclp" in f:
        eds = [d for d in b[0].iter("{*}div") if d.get("type") == "edition"]
        src = "DCLP"
        bi = r.find(".//{*}profileDesc")
    else:
        eds = [b[0]]
        src = "LIT"
    out = []
    for d in eds:
        for h in list(d):
            walk(h, out)
    a = norm("".join(out))
    herc = False
    if src == "DCLP":
        herc = b"erculan" in open(f, "rb").read()
    return f[6:], src + ("H" if herc else ""), au, ti, a


if __name__ == "__main__":
    fs = (
        glob.glob(D + "dclp/DCLP/**/*.xml", recursive=True)
        + glob.glob(D + "perseus/data/**/*grc*.xml", recursive=True)
        + glob.glob(D + "f1k/data/**/*grc*.xml", recursive=True)
    )
    with Pool(4) as p:
        R = [x for x in p.imap(do, fs, 20) if x and len(x[4]) >= 15]
    arr = []
    meta = []
    pos = 0
    for f, s, au, ti, a in R:
        meta.append((pos, len(a), s, au, ti, f))
        arr += [a, np.array([24] * 8, np.uint8)]
        pos += len(a) + 8
    A = np.concatenate(arr)
    np.save("corpus.npy", A)
    json.dump(meta, open("meta.json", "w"), ensure_ascii=False)
    from collections import Counter

    c = Counter()
    n = Counter()
    for m in meta:
        c[m[2]] += m[1]
        n[m[2]] += 1
    print(len(A), c, n)
    for m in sorted([m for m in meta if m[2] == "DCLPH"], key=lambda m: -m[1])[:60]:
        print(m[1], m[3], m[4][:80], m[5])

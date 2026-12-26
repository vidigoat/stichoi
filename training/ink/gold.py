import re, unicodedata, sys
from corpus import norm

t = open("../dl/ax.txt").read()
i = t.index("\nCol. 5\n")
t = t[i:]


def cols():
    C = {}
    parts = re.split(r"\nCol\. (\d+)\n", "\n" + t)
    for k in range(1, len(parts) - 1, 2):
        n = int(parts[k])
        b = parts[k + 1]
        b = b.split("«")[0]
        L = []
        for l in b.split("\n"):
            if re.search(r"[a-zA-Z\\]", l) or l.startswith("lost"):
                if L and re.match(r"^\d+ ", l):
                    break
                continue
            if L and re.match(r"^\d+ (sq|fort|\S*$)", l):
                break
            m = re.sub(r"^\s*\d+\s", "", l)
            if not re.search("[\u0370-\u03ff\u1f00-\u1fff\u0323]", m):
                continue
            L.append(m.strip())
        C[n] = L[:12]
    return C


def seq(l):
    """letters as ints; dots (unread) and bracketed lost letters -> 24"""
    o = []
    br = False
    for c in unicodedata.normalize("NFD", l.replace("\u0323\u0323", "\u0323")):
        if c == "[":
            br = True
        elif c == "]":
            br = False
        elif c == "\u0323" and o and o[-1] == "sp":
            o[-1] = 24
        elif c.isspace():
            o.append("sp")
        else:
            a = norm(c)
            if len(a):
                o.append(24 if br else int(a[0]))
    return [x for x in o if x != "sp"]


if __name__ == "__main__":
    C = cols()
    A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ."
    for n in range(9, 23):
        if n in C:
            print(n)
            [print("  ", i + 1, "".join(A[x] for x in seq(l))) for i, l in enumerate(C[n])]

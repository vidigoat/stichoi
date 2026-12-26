import re
from gold import seq


def ncols():
    t = open("../dl/nic.txt").read().replace("\n@@\n", "\n")
    C = {}
    P = re.split(r"\n\s*col\. ?-(\d+)\s*\n", t)
    for k in range(1, len(P) - 1, 2):
        n = -int(P[k])
        L = []
        for l in P[k + 1].split("\n"):
            if "«" in l:
                break
            if re.match(r"^\s*- - -", l):
                if L:
                    break
                continue
            if "CRONACHE" in l or re.search("[a-zA-Z±]{2,}", l) or not re.search("[\u0370-\u03ff\u1f00-\u1fff\u0323]", l):
                if "±" in l:
                    L.append("")
                continue
            L.append(re.sub(r"^\s*\d+\s", "", l))
        if len(L) > len(C.get(n, [])):
            C[n] = L
    return C


if __name__ == "__main__":
    A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ."
    C = ncols()
    for n in sorted(C):
        s = [seq(l) for l in C[n]]
        print(n, len(s), sum(x != 24 for l in s for x in l), " / ".join("".join(A[x] for x in l) for l in s[2:7]))

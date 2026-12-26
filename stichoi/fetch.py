"""Public collections of Greek texts, downloaded from their own homes. Nothing of them is shipped with this package."""
import io
import json
import os
import re
import tarfile
import urllib.request

from .library import epidoc

SOURCES = {
    "herculaneum": dict(repo="DCLP/idp.data", at="7c6a99f7539523760e74070ac0f00ff86da32724", only=r"/DCLP/.*\.xml$", inside=b"erculan",
                        what="papyri from Herculaneum in the Digital Corpus of Literary Papyri", licence="CC BY 3.0"),
    "papyri": dict(repo="DCLP/idp.data", at="7c6a99f7539523760e74070ac0f00ff86da32724", only=r"/DCLP/.*\.xml$",
                   what="all literary papyri with a text in the Digital Corpus of Literary Papyri", licence="CC BY 3.0"),
    "perseus": dict(repo="PerseusDL/canonical-greekLit", at="7d430e754771db61a4ae6dc3e79965bf937623e9", only=r"/data/.*grc.*\.xml$",
                    what="Greek literature of the Perseus Digital Library", licence="CC BY-SA 4.0"),
    "first1k": dict(repo="OpenGreekAndLatin/First1KGreek", at="7d1ceb0a8849a07f79705836bd573917432bd173", only=r"/data/.*grc.*\.xml$",
                    what="Greek literature of the First Thousand Years of Greek project", licence="CC BY-SA 4.0"),
}


class _Counted(io.RawIOBase):
    def __init__(self, f, log):
        self.f, self.log, self.n, self.next = f, log, 0, 100e6

    def readable(self):
        return True

    def readinto(self, b):
        d = self.f.read(len(b))
        b[:len(d)] = d
        self.n += len(d)
        if self.n > self.next:
            self.log(f"  {self.n / 1e6:.0f} MB read")
            self.next += 100e6
        return len(d)


def fetch(name, log=print):
    """[(title [file], letters)] of one collection, read from GitHub at a fixed version."""
    s = SOURCES[name]
    url = f"https://codeload.github.com/{s['repo']}/tar.gz/{s['at']}"
    log(f"{name}: {s['what']} ({s['licence']})")
    out = []
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "stichoi"}), timeout=120) as f:
        with tarfile.open(fileobj=io.BufferedReader(_Counted(f, log), 1 << 20), mode="r|gz") as t:
            for m in t:
                if not m.isfile() or not re.search(s["only"], m.name):
                    continue
                d = t.extractfile(m).read()
                if s.get("inside") and s["inside"] not in d:
                    continue
                try:
                    r = epidoc(d)
                except Exception:                                       # a broken file must not lose the other thousands
                    r = None
                if r:
                    out.append((f"{r[0]} [{os.path.basename(m.name)[:-4]}]", r[1]))
    log(f"  {len(out)} texts, {sum(int((a < 24).sum()) for _, a in out):,} letters")
    return out


def note(path, names):
    with open(path, "w") as f:
        json.dump({n: {k: SOURCES[n][k] for k in ("repo", "at", "what", "licence")} for n in names}, f, indent=1)

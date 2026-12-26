"""stichoi demo | library | blend | sharpen | export | find | label | read | teach | score"""
import argparse
import json
import os
import sys

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(prog="stichoi", description="Find which known text stands in an ink picture of a papyrus, and turn it into letter labels.")
    s = p.add_subparsers(dest="do", required=True, metavar="command")

    q = s.add_parser("demo", help="draw a damaged practice page and run the steps on it")
    q.add_argument("out", help="folder to write")
    q.add_argument("--reader", required=True)

    q = s.add_parser("library", help="collect Greek texts into one library file")
    q.add_argument("out", help="library file to write, .npz")
    q.add_argument("--get", nargs="+", default=[], metavar="NAME", help="download collections: herculaneum, papyri, perseus, first1k")
    q.add_argument("--add", nargs="+", default=[], metavar="PATH", help="your own texts: .txt in editor's marks, TEI or EpiDoc .xml, .npz libraries, or folders")
    q.add_argument("--tables", action="store_true", help="keep number tables and diagram letters, which can match faint letters by chance")

    q = s.add_parser("blend", help="join ink pictures of one surface, from different scans or models, into one")
    q.add_argument("pictures", nargs="+", help="the first one gives the size")
    q.add_argument("--out", required=True, help="picture to write, .png")

    q = s.add_parser("sharpen", help="PHerc. Paris. 4 only: a clearer ink picture: the organisers' 2.4 um picture averaged with their 3D ink map and a small ink model")
    q.add_argument("picture", metavar="SEGMENT", help="name of a segment, such as 20231016151002 or 20260701183151; or your file of the organisers' ds8 picture of it")
    q.add_argument("--ink", required=True, help="weights of the ink model, readers/ink-paris4.pt")
    q.add_argument("--segment", help="the segment's name, if you give a file whose name does not tell it")
    q.add_argument("--x", type=int, nargs=2, metavar=("FROM", "TO"), help="only this strip, in pixels of the picture; the rest is left blank")
    q.add_argument("--no-map", action="store_true", help="leave out the organisers' 3D ink map: only their picture and the small model")
    q.add_argument("--models", nargs="+", help="use only these models of the file, for tests on columns they were not taught on")
    q.add_argument("--out", required=True, help="picture to write, .png")

    q = s.add_parser("export", help="PHerc. Paris. 4 only: write improved pictures under the organisers' names, as JPEG and OME-Zarr, for VC3D, napari and neuroglancer")
    q.add_argument("pictures", nargs="*", help="pictures from `stichoi sharpen`, 19.2 um per pixel")
    q.add_argument("--out", help="folder to write; inside it the organisers' folders and names are used")
    q.add_argument("--segment", help="the segment's folder name in the bucket, for one picture; read from the path if left out")
    q.add_argument("--labels", action="store_true", help="also write candidate ink labels: inklabels.zarr where the picture is above 0.7, and supervision.zarr, which leaves out what lies between 0.15 and 0.7")
    q.add_argument("--vc3d", action="store_true", help="also put the JPEG into VC3D's cache in place of the organisers' picture")
    q.add_argument("--vc3d-undo", nargs="+", metavar="SEGMENT", help="take it out again")
    q.add_argument("--cache", help="VC3D's remote cache folder, if it is not the usual one (`vc_cache_root` prints it)")

    q = s.add_parser("score", help="count the letters of a known text that can be read in ink pictures of one surface")
    q.add_argument("pictures", nargs="+")
    q.add_argument("--reader", required=True)
    q.add_argument("--text", required=True, nargs="+")
    q.add_argument("--um", type=float, nargs="+", help="pixel size: one for all pictures, or one for each")
    q.add_argument("--json", help="also write every line's counts to this file")

    q = s.add_parser("find", help="search pictures for a known text")
    q.add_argument("pictures", nargs="+")
    q.add_argument("--reader", required=True, help="weights of the letter reader")
    q.add_argument("--library", required=True, help="from `stichoi library`")
    q.add_argument("--um", type=float, help="pixel size of the picture in micrometres; read from the organisers' file names if left out")
    q.add_argument("--json", help="also write everything to this file")

    q = s.add_parser("read", help="draft reading of an unknown text: only the letters that are likely enough")
    q.add_argument("pictures", nargs="+")
    q.add_argument("--reader", required=True)
    q.add_argument("--um", type=float)
    q.add_argument("--mesh", help="tifxyz folder of the surface: adds each letter's place on the scan (one picture only)")
    q.add_argument("--out", required=True, help="folder for the drafts")

    for name, text in (("label", "set a transcription on a picture, letter by letter"), ("teach", "teach the reader the hand of placed columns")):
        q = s.add_parser(name, help=text)
        q.add_argument("pictures", nargs="+")
        q.add_argument("--reader", required=True)
        q.add_argument("--text", required=True, nargs="+", help="transcription, .txt in editor's marks; `# name` starts a column, one line of papyrus per line")
        q.add_argument("--um", type=float)
        q.add_argument("--out", required=True, help="folder for the labels" if name == "label" else "weights to write")
        q.add_argument("--least", type=float, default=10., help="points above chance a column needs to count as found (10)")
        if name == "label":
            q.add_argument("--mesh", help="tifxyz folder of the surface: adds each letter's place on the scan (one picture only)")
            q.add_argument("--shapes", action="store_true", help="where the picture shows less than half of a letter, draw the scribe's own average shape of it")
        else:
            q.add_argument("--columns", nargs="+", help="teach only from these columns, and keep the others to test on")
            q.add_argument("--rounds", type=int, default=2, help="times to place the lines and teach from them (2)")
            q.add_argument("--steps", type=int, default=400, help="training steps per round (400, about 5 minutes on 4 cores)")
    a = p.parse_args(argv)
    try:
        _check(a)
        return globals()["_" + a.do](a) or 0
    except (ValueError, OSError, KeyError) as e:
        print(f"stichoi: {str(e) if isinstance(e, OSError) else e.args[0] if e.args else e}", file=sys.stderr)
        return 2


def _check(a):
    """Find what would go wrong at the end before the long work begins."""
    if any(not u > 0 for u in np.atleast_1d(getattr(a, "um", None) or 1)):
        raise ValueError("--um must be above 0")
    if getattr(a, "rounds", 1) < 1 or getattr(a, "steps", 1) < 1:
        raise ValueError("--rounds and --steps must be 1 or more")
    for f in [getattr(a, "json", None), a.out if a.do in ("teach", "library", "blend", "sharpen") else None]:
        if f and not os.path.isdir(os.path.dirname(os.path.abspath(f))):
            raise ValueError(f"{f}: the folder does not exist")
    if a.do in ("label", "read"):
        if a.mesh and len(a.pictures) > 1:
            raise ValueError("--mesh belongs to one picture: give the pictures one by one")
        names = [_name(f) for f in a.pictures]
        if len(set(names)) < len(names):
            raise ValueError("two pictures have the same file name and would overwrite each other: use different --out folders")


def _name(f):
    return os.path.splitext(os.path.basename(f))[0]


def _demo(a):
    from . import demo
    p, t, gone, every = demo.write(a.out)
    print(f"{p}: {every} letters of Epicurus, {gone} of them rubbed out")
    l = os.path.join(a.out, "library.npz")
    for step in (["library", l, "--add", t], ["find", p, "--um", "19.2", "--reader", a.reader, "--library", l],
                 ["label", p, "--um", "19.2", "--reader", a.reader, "--text", t, "--shapes", "--out", os.path.join(a.out, "labels")]):
        print("\n$ stichoi " + " ".join(step))
        r = main(step)
        if r:
            return r


def _library(a):
    from . import fetch
    from .library import Library, gather, prose
    for n in a.get:
        if n not in fetch.SOURCES:
            raise ValueError(f"unknown collection {n}; there are {', '.join(fetch.SOURCES)}")
    texts = gather(a.add)
    for n in a.get:
        texts += fetch.fetch(n)
    if not texts:
        raise ValueError("nothing to collect: give --get or --add")
    texts = [(n, np.asarray(t, np.uint8)) for n, t in texts if len(t)]
    lost = 0
    if not a.tables and sum(len(t) for _, t in texts) >= 200_000:
        texts, lost = prose(texts)
    l = Library(texts)
    l.save(a.out)
    if a.get:
        fetch.note(os.path.splitext(a.out)[0] + ".sources.json", a.get)
    print(f"{a.out}: {len(l.names)} texts, {int((l.letters < 24).sum()):,} letters" + (f"; {lost:,} letters of number tables and the like left out" if lost else ""))


def _blend(a):
    import cv2

    from .picture import blend
    p = [cv2.imread(f, 0) for f in a.pictures]
    if any(q is None for q in p):
        raise ValueError(f"{a.pictures[[q is None for q in p].index(True)]}: not a picture that can be opened")
    if not a.out.lower().endswith((".png", ".tif", ".tiff", ".jpg")):
        raise ValueError(f"{a.out}: give a name that ends in .png")
    if not cv2.imwrite(a.out, blend(p[0], p[1:])):
        raise ValueError(f"{a.out}: cannot be written")
    from .picture import pixel_um
    u = pixel_um(a.pictures[0])
    print(f"{a.out}: {p[0].shape[1]} x {p[0].shape[0]} pixels" + (f"; use it with --um {u:g}" if u else ""))


def _sharpen(a):
    import cv2

    from . import sharpen
    if not a.out.lower().endswith(".png"):
        raise ValueError(f"{a.out}: give a name that ends in .png")
    if os.path.exists(a.picture):
        im, segment = cv2.imread(a.picture, 0), a.segment or sharpen.segment_of(a.picture)
        if im is None:
            raise ValueError(f"{a.picture}: not a picture that can be opened")
        if not segment:
            raise ValueError("the file name does not tell the segment: add --segment")
        segment = sharpen.folder(segment)
    else:
        segment = sharpen.folder(a.picture)
        im = sharpen.published(segment)
    x = a.x or (0, im.shape[1])
    if not 0 <= x[0] < min(x[1], im.shape[1]):
        raise ValueError(f"--x takes two pixels of the picture, the smaller one first; it is {im.shape[1]} wide")
    layers = sharpen.Layers(sharpen.URL.format(segment))
    nets = sharpen.load(a.ink, a.models)
    if a.no_map:
        third = None
    else:
        from . import map3d
        third = map3d.picture(segment, im.shape, *x)
    out = sharpen.sharpen(nets, layers, im, *x, third=third)
    out[:, :x[0]] = out[:, x[1]:] = 0
    if layers.missing:
        print(f"  {layers.missing} blocks of the scan hold no papyrus and are not stored; that is normal at the edges")
    if a.models is None and segment.startswith("2023"):
        print("  careful: the ink models were taught on some of the published columns; to test on those, see --models and readers/README.md")
    if not cv2.imwrite(a.out, out):
        raise ValueError(f"{a.out}: cannot be written")
    print(f"{a.out}: use it with --um 19.2" + ("; it is blank outside the strip" if a.x else ""))


def _export(a):
    from . import export as e
    for s in a.vc3d_undo or []:
        f, there = e.undo_in_vc3d(s, a.cache)
        print("removed" if there else "nothing there:", f)
    if bool(a.pictures) != bool(a.out) or not (a.pictures or a.vc3d_undo) or a.segment and len(a.pictures) != 1:
        raise ValueError("give pictures and --out; --segment goes with one picture")
    if len({a.segment or e.segment_of(f) for f in a.pictures}) < len(a.pictures):
        raise ValueError("two of the pictures belong to the same segment, or to none that their names tell")
    for f in a.pictures:
        s = a.segment or e.segment_of(f)
        size = e.size_of(s) if s else None
        if s and not size:
            print("  no connection: the picture's size was not compared with the surface")
        jpg, zarr = e.export(f, a.out, s, size)
        print(f"{jpg}\n{zarr}")
        if a.labels:
            print("\n".join(e.labels(f, a.out, s)))
        if a.vc3d:
            print(f"{e.show_in_vc3d(jpg, s, a.cache)}\n  VC3D now shows this picture as the organisers' ink-detection-downsampled of {s}; --vc3d-undo {s} takes it back")


def _score(a):
    from . import find, reader, score
    from .library import Library, transcription
    from .picture import Picture
    net, cols = reader.load(a.reader), [c for f in a.text for c in transcription(f)]
    if not cols:
        raise ValueError("the transcription holds no Greek text")
    ums = a.um or [None] * len(a.pictures)
    ums = ums * len(a.pictures) if len(ums) == 1 else ums
    if len(ums) != len(a.pictures):
        raise ValueError("give --um once, or once for each picture")
    pics = [Picture(f, u) for f, u in zip(a.pictures, ums)]
    lib = Library([(n, np.concatenate(ls)) for n, ls in cols])
    spots = [{h["index"]: (h["x"] / p.full[1], h["width"] / p.full[1], h["above"]) for h in
              find.claims(find.find(net, f, lib, u, looks=((1., False),), keep=len(cols)))} for f, u, p in zip(a.pictures, ums, pics)]
    total, every = np.zeros((3, len(pics))), []
    known = 0
    for i in sorted({i for s in spots for i in s}):
        best = max((s[i] for s in spots if i in s), key=lambda q: q[2])
        r = score.score(net, pics, cols[i][1], [tuple(v * p.full[1] for v in s.get(i, best)[:2]) for s, p in zip(spots, pics)])
        if r is None:
            continue
        every.append(dict(column=cols[i][0], lines=r["lines"]))
        known += sum(l["known"] for l in r["lines"])
        for l in r["lines"]:
            total += [l["right"], l["chance"], l["edits"]]
        print(f"column {cols[i][0]}: {len(r['lines'])} lines")
    if not known:
        print("no column of the transcription stands on these pictures")
        return 1
    print(f"{known} known letters\n{'read right':>12}{'by chance':>12}{'edits':>12}")
    for f, r, c, e in zip(a.pictures, *total):
        print(f"{r / known:12.1%}{c / known:12.1%}{e / known:12.2f}  {f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(dict(pictures=a.pictures, known=known, columns=every), f, ensure_ascii=False, indent=1)


def _find(a):
    from . import find, reader
    from .library import Library
    net, lib, every = reader.load(a.reader), Library.load(a.library), []
    for f in a.pictures:
        r = find.find(net, f, lib, a.um)
        c = find.claims(r)
        every.append(dict(picture=f, claims=c, looks=r))
        g = [v for x in r if not x["mirrored"] and x["zoom"] == 1 for v in x["greek"] if v is not None]
        print(f"{f}: {max(x['lines'] for x in r)} rows of writing" + (f", {sum(v >= find.READS for v in g)} of {len(g)} stretches read like Greek" if g else ""))
        for h in c:
            print(f"  {h['text']}: {h['score']} points, chance reaches {h['chance']}, at x {h['x']} y {h['y']}{', mirrored' if h['mirrored'] else ''}")
        if not c:
            b = max((h for x in r for h in x["hits"]), key=lambda h: h["above"], default=None)
            if g and max(g) < find.READS:
                print("  the reader cannot read this picture, so a miss says nothing about the text")
            print("  no text found" + (f"; the best, {b['text']}, stands {b['above']} above chance and {find.CLAIM:g} are needed" if b else ""))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(every, f, ensure_ascii=False, indent=1)


def _placed(a, net=None):
    """For each picture: (file, picture array, Picture, lines, [(column, placed lines, summary)])"""
    import cv2
    import numpy as np

    from . import align, find, reader
    from .library import Library, transcription
    from .picture import Picture, pixel_um
    net = net or reader.load(a.reader)
    cols = [c for f in a.text for c in transcription(f)]
    if not cols:
        raise ValueError("the transcription holds no Greek text")
    if len({_safe(n) for n, _ in cols}) < len(cols):
        raise ValueError("two columns of the transcription have the same name, or names that differ only in punctuation")
    lib = Library([(n, np.concatenate(ls)) for n, ls in cols])
    out = []
    for f in a.pictures:
        r = find.find(net, f, lib, a.um, keep=len(cols))
        got = []
        lines, pics = {}, {}
        for h in find.claims(r, a.least):
            k = h["zoom"], h["mirrored"]
            if k not in pics:
                pics[k] = Picture(f, a.um, *k)
                lines[k] = reader.read(net, pics[k])
            name, text = cols[h["index"]]
            o, m = align.place(net, pics[k], text, h["x"] if not h["mirrored"] else h["x"] - h["width"], h["width"], lines=lines[k])
            seen = np.mean([l["seen"] >= .5 for q in o for l in q["letters"] if l["letter"] < 24]) if o else 0
            print(f"{f}: column {name}, {h['above']} above chance, {m['firm']} of {m['lines']} lines stand firmly "
                  f"(support {m['chain']}, shuffled letters reach {m['chance']}: {m['stands']} deviations above them), {100 * seen:.0f}% of the letters seen, lines {m['apart']} mm apart")
            if m["apart"] and not 4.5 <= m["apart"] <= 9:
                print("  careful: lines of papyri mostly stand 5 to 8 mm apart; check --um")
            need = align.needed(m)
            if m["stands"] < align.STANDS or m["firm"] < need:
                print(f"  left out: {align.STANDS:g} deviations and {need} firm lines are needed, so this text probably does not stand here")
                continue
            if o:
                got.append((name, o, dict(m, above=h["above"], seen=round(float(seen), 3)), pics[k], lines[k]))
        if not got:
            print(f"{f}: no column of the transcription found" + ("" if got else f"; if one should be there, check the pixel size (used: {a.um or pixel_um(f):g} micrometres)"))
        out.append((f, cv2.imread(f, 0), got))
    return net, out


def _label(a):
    import cv2

    if os.path.exists(a.out) and not os.path.isdir(a.out):
        raise ValueError(f"{a.out}: is a file; --out takes a folder")
    from . import labels
    mesh = labels.Mesh(a.mesh) if a.mesh else None
    if mesh:
        p = cv2.imread(a.pictures[0], 0)
        if p is not None:
            mesh.at([0], [0], p.shape)                                  # fails now if the two do not belong together
    _, done = _placed(a)
    if not any(g for _, _, g in done):
        return 1
    shapes, size = labels.scribe([(p, o) for _, p, g in done for _, o, *_ in g])
    for _, p, g in done:
        for _, o, *_ in g:
            labels.verify(p, o, shapes, size)
    os.makedirs(a.out, exist_ok=True)
    for f, p, g in done:
        if not g:
            continue
        base = os.path.join(a.out, _name(f))
        table = [r for n, o, *_ in g for r in labels.rows(n, o, mesh, p.shape)]
        labels.write_rows(base + "-letters.csv", table)
        l, m, drawn = labels.draw(p, [r for _, o, *_ in g for r in o], shapes if a.shapes else None, size)
        cv2.imwrite(base + "-inklabels.png", l)
        cv2.imwrite(base + "-mask.png", m)
        for n, o, *_ in g:
            _picture(f"{base}-{_safe(n)}", labels.overlay(p, o))
        with open(base + "-summary.json", "w", encoding="utf-8") as h:
            json.dump(dict(picture=os.path.basename(f), reader=os.path.basename(a.reader), um=g[0][3].um, surface=dict(folder=os.path.basename(os.path.normpath(a.mesh)), **mesh.meta) if mesh else None, columns={n: s for n, _, s, *_ in g}, letters=len(table), sure=sum(r["sure"] for r in table),
                           shapes_drawn=drawn, shapes_from={} if not a.shapes else {labels.LETTERS[k]: v[1] for k, v in shapes.items()}), h, ensure_ascii=False, indent=1)
        print(f"{base}-*: {len(table)} letters, {sum(r['sure'] for r in table)} of them sure" + (f"; {odd} where the reader sees another letter" if (odd := sum(bool(r["reader_sees"]) for r in table)) else "") + (f", {drawn} drawn with the scribe's shape" if a.shapes else ""))


def _read(a):
    import csv

    import cv2

    from . import draft, labels, reader
    from .picture import Picture
    if os.path.exists(a.out) and not os.path.isdir(a.out):
        raise ValueError(f"{a.out}: is a file; --out takes a folder")
    net, mesh = reader.load(a.reader), labels.Mesh(a.mesh) if a.mesh else None
    os.makedirs(a.out, exist_ok=True)
    for f in a.pictures:
        pic = Picture(f, a.um)
        if mesh:
            mesh.at([0], [0], pic.full)
        got = draft.draft(net, pic)
        table = draft.rows(pic, got, mesh)
        base = os.path.join(a.out, _name(f))
        for end in ("csv", "txt", "jpg", "png"):                        # what an earlier run left would look like the result of this one
            if os.path.exists(f"{base}-draft.{end}"):
                os.remove(f"{base}-draft.{end}")
        if not table:
            print(f"{f}: nothing here reads like Greek; if it should, check the pixel size (used: {pic.um:g} micrometres)")
            continue
        gaps = [q[0]["y"] - p[0]["y"] for b in draft.lines(got) for p, q in zip(b, b[1:]) if q[0]["row"] == p[0]["row"] + 1]
        apart = (pic.to_full(0, float(np.median(gaps)))[1] - pic.to_full(0, 0)[1]) * pic.um / 1000 if len(gaps) >= 3 else 6
        if not 4.5 <= apart <= 9:
            print(f"  careful: the lines here stand {apart:.1f} mm apart, those of papyri mostly 5 to 8; check --um")
        with open(base + "-draft.csv", "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, list(table[0]))
            w.writeheader()
            w.writerows(table)
        with open(base + "-draft.txt", "w", encoding="utf-8") as h:
            for n, block in enumerate(draft.lines(got)):
                x, y = pic.to_full(block[0][0]["x0"], block[0][0]["y"])
                h.write(f"# block {n + 1}, from x {x:.0f} y {y:.0f}\n" + "\n".join(l for _, l in block) + "\n\n")
        _picture(base + "-draft", draft.overlay(pic, cv2.imread(f, 0), got))
        shown = [r["probability"] for r in table if r["shown"]]
        print(f"{base}-draft.*: {len(table)} letters seen, {len(shown)} shown, {sum(p >= draft.FIRM for p in shown)} of them at {draft.FIRM:g} or more")


def _picture(path, rgb):
    """Saves a picture as JPEG, or as PNG where a side is too long for JPEG."""
    import cv2
    end = ".jpg" if max(rgb.shape[:2]) <= 65_000 else ".png"
    if not cv2.imwrite(path + end, rgb[..., ::-1]):
        raise ValueError(f"{path}{end}: could not be written")


def _safe(n):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in n)


def _teach(a):
    import torch

    from . import teach
    net = None
    for r in range(a.rounds):
        net, done = _placed(a, net)
        names = {n for _, _, g in done for n, *_ in g}
        if a.columns and set(a.columns) - names:
            raise ValueError(f"not found on the pictures: {', '.join(sorted(set(a.columns) - names))}; found: {', '.join(sorted(names)) or 'none'}")
        known = [k for _, _, g in done for n, o, _, pic, lines in g if not a.columns or n in a.columns for k in teach.lines_of(pic, lines, o)]
        print(f"round {r + 1} of {a.rounds}: teaching from {len(known)} lines, {sum(len(y) for _, y in known)} letters")
        net = teach.teach(net, known, a.steps)
    torch.save(net.state_dict(), a.out)
    print(a.out)

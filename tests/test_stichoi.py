import json

import cv2
import numpy as np
import pytest
import tifffile

from stichoi import align, cli, find, labels, score
from stichoi.alphabet import FREQUENCY, decode, encode, transcribed
from stichoi.library import Library, epidoc, transcription
from stichoi.picture import READING_UM, Picture, blend
from stichoi.reader import FRAME, Line, evidence

rng = np.random.default_rng(0)
UM = 19.2                                                               # pixel size of the test pictures: 4 pixels per reading pixel


def text(n):
    return rng.choice(24, n, p=FREQUENCY).astype(np.uint8)


def written(lines, wrong=0., pitch=10, x0=200, y0=100, apart=75):
    """What a reader would give for these lines: one Line each, `pitch` steps per letter, a share of the letters read wrongly."""
    out = []
    for k, g in enumerate(lines):
        p = np.full((len(g) * pitch + 20, 25), .002)
        p[:, 24] = .95
        for i, c in enumerate(g):
            p[10 + i * pitch:13 + i * pitch] = .002
            p[10 + i * pitch:13 + i * pitch, c] = .95
            if rng.random() < wrong:                                    # another letter looks likelier, the right one stays possible
                p[10 + i * pitch:13 + i * pitch, c] = .08
                p[10 + i * pitch:13 + i * pitch, rng.integers(24)] = .8
        y = float(y0 + k * apart)
        w = len(p) * FRAME
        out.append(Line((np.array([x0, x0 + w]), np.array([y, y])), x0, np.full(w, y, np.float32), p))
    return out


def test_letters():
    assert decode(encode("Ἐπίκουρος, σοφός")) == "ΕΠΙΚΟΥΡΟΣΣΟΦΟΣ"
    assert decode(encode("ϲοφίᾳ")) == "ΣΟΦΙΑ"                           # lunate sigma, iota subscript dropped
    assert decode(transcribed("[κα]ὶ τ̣ο̣")) == "··ΙΤΟ"
    assert decode(transcribed("τ ̣ ν")) == "Τ·Ν"
    assert decode(transcribed("κρίθ̣ινoϲ")) == "ΚΡΙΘΙΝΟΣ"               # a Latin o typed in a Greek word
    assert decode(transcribed("ἡμῶν. καὶ")) == "ΗΜΩΝΚΑΙ"                # a full stop is no letter
    assert decode(transcribed("ἡμ..ν .αὶ")) == "ΗΜ··Ν·ΑΙ"
    assert len(transcribed("vacat")) == 0


def test_transcription_columns(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("# one\n\nκαὶ τὸ\n\nμὲν οὖν\n\n# two\nἀλλά\n", encoding="utf-8")
    c = transcription(str(f))
    assert [n for n, _ in c] == ["one", "two"]
    assert [decode(l) for l in c[0][1]] == ["ΚΑΙΤΟ", "", "ΜΕΝΟΥΝ"]      # an empty line inside a column is a lost line


def test_restoration_over_the_end_of_a_line(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("καὶ τ[ὸ\nμὲ]ν οὖν\nτὸ [κα\nμὲν\n", encoding="utf-8")
    assert [decode(l) for l in transcription(str(f))[0][1]] == ["ΚΑΙΤ·", "··ΝΟΥΝ", "ΤΟ··", "ΜΕΝ"]
    f.write_bytes("καὶ".encode("cp1253", "ignore") + b"\xea\xe1")
    with pytest.raises(ValueError, match="UTF-8"):
        transcription(str(f))


def test_epidoc():
    x = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt><title>P.Test 1</title></titleStmt></fileDesc></teiHeader><text><body>
    <div type="edition"><ab><lb n="1"/>περὶ τῶν <gap reason="lost"/> θεῶν<note>σχόλιον</note> καὶ <supplied>μέν</supplied></ab></div>
    <div type="translation"><p>ψψψ</p></div></body></text></TEI>"""
    t, a = epidoc(x.encode())
    assert t == "P.Test 1" and decode(a) == "ΠΕΡΙΤΩΝ·ΘΕΩΝΚΑΙΜΕΝ"
    assert epidoc(b"<TEI><text><body>no Greek</body></text></TEI>") is None


@pytest.fixture(scope="module")
def library():
    return Library([(f"text {i}", text(20000)) for i in range(10)])


def test_library_finds_a_badly_read_passage(library, tmp_path):
    a = library.text(6)[5000:5108]
    lines = written([a[i:i + 18] for i in range(0, 108, 18)], wrong=.4)
    pieces = [np.array(evidence(l.p)[0]) for l in lines]
    f, b = library.search(pieces, [0] * 6)
    i, at = library.place(f[1])
    assert library.names[i] == "text 6" and abs(at - 5090) <= 3 and f[0] > b[0] + 10
    library.save(tmp_path / "l.npz")
    again = Library.load(tmp_path / "l.npz")
    assert again.names == library.names and again.search(pieces, [0] * 6)[0][0] == f[0]


def test_match_over_the_end_of_a_text_is_named_after_the_right_one(library):
    a = np.concatenate([library.text(4)[-90:], text(40)])               # the writing goes on after the text we know
    lines = written([a[i:i + 18] for i in range(0, 126, 18)], wrong=.2)
    pic = np.full((3600, 4800), 100, np.uint8)
    c = find.claims(find.find(None, pic, library, UM, looks=((1., False),), lines=lines))
    assert [h["text"] for h in c] == ["text 4"]


def test_library_stays_silent_without_the_text(library):
    for _ in range(5):
        lines = written([text(18) for _ in range(6)])
        f, b = library.search([np.array(evidence(l.p)[0]) for l in lines], [0] * 6)
        assert f[0] < b[0] + 10


def test_find_and_claims(library):
    a = library.text(3)[700:880]
    lines = written([a[i:i + 18] for i in range(0, 180, 18)], wrong=.3)
    pic = np.full((3600, 4800), 100, np.uint8)
    r = find.find(None, pic, library, UM, looks=((1., False),), lines=lines)
    c = find.claims(r)
    assert [h["text"] for h in c] == ["text 3"]
    assert not find.claims(find.find(None, pic, library, UM, looks=((1., False),), lines=written([text(18) for _ in range(10)])))


@pytest.mark.parametrize("mirrored", [False, True])
def test_place_puts_letters_where_they_are(mirrored):
    t = [text(rng.integers(14, 20)) for _ in range(9)]
    seen = t[:4] + t[5:]                                                # the picture lost line 5
    lines = written(seen, wrong=.25)
    for l in lines[4:]:
        l.y += 75
        l.row = l.row[0], l.row[1] + 75
    pic = Picture(np.full((3600, 4800), 100, np.uint8), UM, mirrored=mirrored)
    a, b = (pic.to_full(x, 0)[0] for x in (200, 200 + 20 * 40))
    o, m = align.place(None, pic, t, min(a, b), abs(b - a), lines=lines)
    assert [r["line"] for r in o] == [0, 1, 2, 3, 5, 6, 7, 8] and m["chain"] > 2 * m["chance"] and m["stands"] > align.STANDS and m["firm"] == 8
    r = o[5]
    x = [l["x"] for l in r["letters"]]
    want = [pic.to_full(200 + (10 + i * 10 + 1.5) * FRAME - .5, 0)[0] for i in range(len(x))]
    assert np.median(np.abs(np.array(x) - want)) < 8                    # a letter is about 100 pixels wide


def _set(t, lines):
    pic = Picture(np.full((4800, 4800), 100, np.uint8), UM)
    return align.place(None, pic, t, pic.to_full(200, 0)[0], 800 / pic.scale, lines=lines)


def test_a_text_that_does_not_stand_here_is_refused():
    t = [text(rng.integers(14, 20)) for _ in range(12)]
    for other in ([text(17) for _ in range(12)], t[::-1]):              # another text, and the right lines in the wrong order
        o, m = _set(other, written(t, wrong=.25))
        assert m["stands"] < align.STANDS or m["firm"] < align.needed(m)


@pytest.mark.parametrize("apart", [66, 75, 89, 100])
def test_line_spacing_is_taken_from_the_page(apart):
    t = [text(rng.integers(14, 20)) for _ in range(10)]
    o, m = _set(t, written(t, wrong=.25, apart=apart))
    assert m["firm"] >= 9 and m["apart"] == pytest.approx(apart * READING_UM / 1000, abs=.05)


def test_a_line_off_the_left_margin_is_not_trusted():
    t = [text(17) for _ in range(9)]
    lines = written(t, wrong=.1)
    lines[4] = written([t[4]], wrong=.1, x0=440, y0=400)[0]             # six letters too far right
    o, m = _set(t, lines)
    assert [r["line"] for r in o if not r["firm"]] == [4] and not any(l["sure"] for l in o[4]["letters"])


def test_picture_scale_and_mirror(tmp_path):
    a = np.full((400, 800), 100, np.uint8)
    p = Picture(a, UM, mirrored=True)
    assert p.a.shape == (100, 200) and p.scale == UM / READING_UM
    x, y = p.to_full(0, 0)
    assert (x, y) == (797.5, 1.5)
    with pytest.raises(ValueError, match="pixel size"):
        Picture(a)
    cv2.imwrite(str(tmp_path / "S-2.4um-x-ds8.jpg"), a)
    assert Picture(str(tmp_path / "S-2.4um-x-ds8.jpg")).um == pytest.approx(19.2)


def _letter(c, x, y, seen=.9, **k):
    return dict(index=0, letter=c, seen=seen, x=x, y=y, w=60., h=80., steps=(0, 1), sure=True, **k)


def test_mesh_gives_the_voxel(tmp_path):
    g = np.mgrid[0:30, 0:40].astype(np.float32)
    x, y, z = 100 + 20 * g[1], np.full(g[0].shape, 50, np.float32), 1000 + 20 * g[0]
    z[:5] = -1
    for c, v in zip("xyz", (x, y, z)):
        tifffile.imwrite(tmp_path / f"{c}.tif", v)
    (tmp_path / "meta.json").write_text(json.dumps(dict(scale=[.05, .05])))
    m = labels.Mesh(str(tmp_path))
    q = m.at([199.5, 10.], [149.5, 10.], (300, 400))                    # the middle of the picture sits on node 15, 20
    assert np.allclose(q[0], [500, 50, 1300]) and np.isnan(q[1]).all()
    with pytest.raises(ValueError, match="proportions"):
        m.at([1.], [1.], (300, 300))


def test_label_and_mask():
    a = np.zeros((300, 900), np.uint8)
    cv2.line(a, (100, 120), (100, 180), 255, 9)
    cv2.line(a, (300, 120), (300, 180), 255, 9)
    cv2.line(a, (500, 120), (500, 180), 255, 9)
    row = dict(line=0, support=5., firm=True, letters=[_letter(8, 100, 150), _letter(8, 300, 150), _letter(8, 500, 150), _letter(8, 700, 150, .1), _letter(24, 800, 150, 0)])
    shapes, size = labels.scribe([(a, [row])])
    assert set(shapes) == {8} and shapes[8][1] == 3
    l, m, n = labels.draw(a, [row], shapes, size)
    assert n == 1 and l[150, 700] == 255 and l[150, 660:680].max() == 0
    assert m[150, 800] == 0 and m[10, 100] == 0 and l[150, 100] == 255 and not l[m == 0].any()
    l, m, _ = labels.draw(a, [row])
    assert l[150, 700] == 0 and m[150, 700] == 255                      # without shapes the empty place counts as "no ink seen"
    assert not labels.draw(a, [dict(row, firm=False)])[1].any()


def test_a_letter_must_look_like_itself():
    a = np.zeros((300, 1300), np.uint8)
    for x in (100, 300, 500, 1100):
        cv2.line(a, (x, 120), (x, 180), 255, 9)
    for x in (700, 900, 1100):
        cv2.line(a, (x - 25, 150), (x + 25, 150), 255, 9)
    l = [_letter(8, x, 150) for x in (100, 300, 500)] + [_letter(18, x, 150) for x in (700, 900, 1100)] + [_letter(8, 700, 150), _letter(8, 1200, 150, .1)]
    row = [dict(line=0, support=5., firm=True, letters=l)]
    shapes, size = labels.scribe([(a, [dict(letters=l[:6])])])
    labels.verify(a, row, shapes, size, best=1)
    assert [q["sure"] for q in l[:3]] == [True] * 3 and not l[6]["sure"]
    assert l[7]["rank"] is None and l[7]["sure"]                        # nothing written there: no reason to doubt the place


def test_commands_explain_errors(tmp_path, capsys):
    assert cli.main(["library", str(tmp_path / "l.npz")]) == 2
    assert cli.main(["library", str(tmp_path / "l.npz"), "--get", "nothing"]) == 2
    assert "herculaneum" in capsys.readouterr().err
    (tmp_path / "no.pt").write_text("no weights")
    for more, says in ((["--um", "-19.2"], "above 0"), ([], "not the weights")):
        assert cli.main(["label", "x/a.jpg", "--reader", str(tmp_path / "no.pt"), "--text", "t", "--out", "o", *more]) == 2
        assert says in capsys.readouterr().err
    assert cli.main(["label", "x/a.jpg", "y/a.jpg", "--reader", "r", "--text", "t", "--out", "o"]) == 2
    assert cli.main(["teach", "a.jpg", "--reader", "r", "--text", "t", "--out", str(tmp_path / "none" / "r.pt")]) == 2
    assert "does not exist" in capsys.readouterr().err
    (tmp_path / "a.txt").write_text("# col 1\nκαὶ τὸ μὲν οὖν\n", encoding="utf-8")
    assert cli.main(["library", str(tmp_path / "l.npz"), "--add", str(tmp_path / "a.txt")]) == 0
    assert "1 texts, 11 letters" in capsys.readouterr().out


def test_blend_keeps_what_either_picture_shows():
    a, b = np.zeros((40, 60), np.uint8), np.zeros((80, 120), np.uint8)
    a[10:14, 10:14] = 200
    b[60:70, 100:110] = 180
    c = blend(a, [b])
    assert c.shape == a.shape and c[12, 12] == 200 and c[32, 52] == 180
    with pytest.raises(ValueError, match="proportions"):
        blend(a, [np.zeros((80, 80), np.uint8)])


def test_letters_read_right():
    a = encode("ΚΑΙΤΟΜΕΝ")
    assert score.right(a, a) == (8, 0)
    assert score.right(a, encode("ΚΑΤΟΛΕΝ")) == (6, 2)
    assert score.right(a, np.zeros(0, np.uint8)) == (0, 8)
    assert score.right(transcribed("[και]το"), encode("ΤΟ")) == (2, 0)
    p = np.full((9, 25), .01)
    p[:, 24] = .9
    p[[1, 2, 6], [3, 3, 3]] = 1                                         # the same letter twice, with a space between
    assert list(score.freely(p)[0]) == [3, 3]


def test_the_better_picture_scores_higher(monkeypatch):
    t = [text(17) for _ in range(9)]
    pics = [Picture(np.full((3600, 4800), 100, np.uint8), UM) for _ in range(2)]
    reads = {id(pics[0]): written(t, wrong=.3), id(pics[1]): written(t, wrong=.1)[:-1]}
    monkeypatch.setattr(score, "read", lambda net, p: reads[id(p)])
    r = score.score(None, pics, t, [(800, 3200), None])
    assert r["by"] == 0 and len(r["lines"]) >= 7
    a, b = (sum(l["right"][i] for l in r["lines"]) for i in (0, 1))
    assert b > a > sum(l["chance"][0] for l in r["lines"])


def test_greek_is_told_from_backwards():
    from stichoi.library import Greek, Library
    rng = np.random.default_rng(0)
    words = [rng.integers(0, 24, n).astype(np.uint8) for n in rng.integers(3, 8, 40)]
    text = lambda n: np.concatenate([words[i] for i in rng.integers(0, 40, n)])
    greek, a = Greek(Library([("a", text(4000))])), text(20)
    e = np.full((len(a), 25), -5.)
    e[np.arange(len(a)), a] = 0
    assert greek([e]) > 7 > -7 > greek([e[::-1]])


def test_number_tables_are_left_out():
    from stichoi.library import prose
    rng = np.random.default_rng(1)
    words = [rng.integers(0, 24, n).astype(np.uint8) for n in rng.integers(3, 8, 60)]
    a = np.concatenate([words[i] for i in rng.integers(0, 60, 9000)])
    b = a.copy()
    b[10000:10600] = rng.integers(0, 24, 600)
    (_, c), = prose([("a", b)])[0]
    assert (c[10100:10500] == 24).all() and (c[:9800] == b[:9800]).mean() > .98


def test_epidoc_edition_line_by_line(tmp_path):
    f = tmp_path / "edition.xml"
    f.write_text("""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div type="edition"><div type="textpart"><head>Col 1</head><ab>
<lb n="1"/><gap reason="lost" extent="unknown" unit="line"/>
<lb n="1"/>κα<unclear>ὶ</unclear> <supplied reason="lost">τὸ</supplied>ν
<lb n="2" break="no"/><gap reason="illegible" quantity="2" unit="character"/><app><lem>λό<lb n="3" break="no"/>γος</lem><rdg>νόμος</rdg></app>
<lb n="4"/><gap quantity="1" unit="line"/>
<lb n="5"/>θεός</ab></div></div></body></text></TEI>""", encoding="utf-8")
    [(name, lines)] = transcription(str(f))
    assert name == "Col 1"
    assert [decode(l) for l in lines][:3] == ["ΚΑΙ··Ν", "··ΛΟ", "ΓΟΣ"] and decode(lines[-1]) == "ΘΕΟΣ"


def test_draft_shows_greek_and_not_greek_backwards():
    from stichoi import draft
    greek = encode("μουσικης δε και των αλλων των τοιουτων ουδεν ειναι προς την αρετην και τον φιλοσοφον βιον λεγουσιν οτι παντες "
                   "οι ανθρωποι την ηδονην διωκουσιν και την λυπην φευγουσιν ωσπερ και τα ζωια")
    ls = [greek[i:i + 18] for i in range(0, len(greek) - 17, 18)]
    pages = [draft.draft(None, None, written(p, wrong=.1)) for p in (ls, [l[::-1] for l in ls])]
    good = [(c == t, p) for r, l in zip(pages[0], ls) for (_, _, c, p), t in zip(r["letters"], l) if len(r["letters"]) == len(l)]
    shown = [q for q, p in good if p >= draft.SHOWN]
    assert len(shown) > .5 * len(greek) and np.mean(shown) > .9
    assert not any(r["letters"] for r in pages[1])


def test_sharpen(tmp_path, monkeypatch):
    import torch

    from stichoi import sharpen
    torch.save({"A": sharpen.Ink().half().state_dict()}, tmp_path / "ink.pt")
    nets = sharpen.load(tmp_path / "ink.pt")

    class Fake:
        shape = [109, 400, 600]

        def window(self, y0, y1, x0, x1, pool):
            return np.full((16, y1 - y0, x1 - x0), 90, np.float32)
    im = np.full((200, 300), 100, np.uint8)
    im[:50] = 0
    out = sharpen.sharpen(nets, Fake(), im, 100, 200, log=lambda s: None)
    assert (out[:50] == 0).all() and (out[:, :100] == im[:, :100]).all() and (out[:, 200:] == im[:, 200:]).all() and (out[50:, 100:200] != 100).any()
    class Empty(Fake):
        def window(self, y0, y1, x0, x1, pool):
            return np.zeros((16, y1 - y0, x1 - x0), np.float32)
    assert (sharpen.sharpen(nets, Empty(), im, log=lambda s: None) == im).all()     # no scan there: nothing changes
    with pytest.raises(ValueError):
        sharpen.sharpen(nets, Fake(), im[:100])
    with pytest.raises(ValueError):
        sharpen.load(tmp_path / "ink.pt", ["B"])
    assert sharpen.segment_of("PHercParis4-20231016151002-2.4um-0.22m-ds8.jpg") == "20231016151002" and sharpen.segment_of("joined.png") is None


def test_map3d(monkeypatch):
    """A flat surface 19 um under a bright sheet of the 3D map: seen, in the right half only; a surface further away sees nothing."""
    from numcodecs import Blosc

    from stichoi import map3d
    y, x = np.mgrid[0:40, 0:60].astype(np.float32) * 20
    block = np.zeros((256, 256, 256), np.uint8)
    block[21, :, 75:] = 255
    size, pack = json.dumps({"shape": [256, 256, 256]}).encode(), Blosc()
    monkeypatch.setattr(map3d, "_get", lambda url: size if url.endswith(".zarray") else pack.encode(block.tobytes()))
    for z, least, most in ((20 * 8 + 3.5, 230, 235), (10 * 8, 36, 36)):
        monkeypatch.setattr(map3d, "surface", lambda s: np.stack([x, y, np.full_like(x, z)], -1))
        p = map3d.picture("s", (100, 150), log=lambda s: None)
        assert (p[5:-5, 5:70] == 36).all() and least <= p[5:-5, 80:-5].min() and p.max() <= most


def test_sharpen_third():
    from stichoi import sharpen

    class Flat:
        shape, missing = (16, 128, 128), 0

        def window(self, y0, y1, x0, x1, pool):
            return np.full((16, y1 - y0, x1 - x0), 70, np.float32)
    im, third = np.full((64, 64), 36, np.uint8), np.zeros((64, 64), np.uint8)
    third[:, 32:] = 235
    nets = [sharpen.Ink().eval()]
    a, b = (sharpen.sharpen(nets, Flat(), im, log=lambda s: None, third=t).astype(int) for t in (None, third))
    assert (a[:, :32] == b[:, :32]).all() and np.abs((b - (2 * a + 235) / 3)[:, 32:]).max() <= 2

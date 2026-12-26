"""Reads back what `stichoi export` writes, with the libraries people use. Those that are not installed are skipped. No network is needed."""
import json
import os

import cv2
import numpy as np
import pytest

from stichoi import export
from stichoi.cli import main

SEGMENT = "20260701183151-w128-129"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A smooth picture with odd sides, more than one block, and an empty corner."""
    d = tmp_path_factory.mktemp("export")
    im = cv2.resize(np.random.default_rng(0).integers(36, 236, (60, 90), np.uint8), (2501, 1207), interpolation=cv2.INTER_CUBIC)
    im[1024:, 2048:] = 0
    f = d / f"{SEGMENT}.png"
    cv2.imwrite(str(f), im)
    return (im, *export.export(f, str(d / "out")))


def test_names(made):
    assert made[1].endswith("PHercParis4/segments/20260701183151-w128-129/ink-detection/downsampled/PHercParis4-20260701183151-2.4um-0.22m-78keV-volume-20260411134726-stichoi-sharpened-ds8.jpg")
    assert export.segment_of(export.place(SEGMENT, export.THEIRS)) == SEGMENT and export.segment_of("20231016151002-2.4um.png") == "20231016151002"
    assert export.segment_of("20260701183124-w010-027.jpg") == "20260701183124-w010-027" and export.segment_of("a.png") is None


def test_jpeg(made):
    im = cv2.imread(made[1], cv2.IMREAD_UNCHANGED)
    assert im.shape == made[0].shape and np.abs(im.astype(int) - made[0]).mean() < 3


def test_jpeg_input_is_copied(made, tmp_path):
    f = tmp_path / f"{SEGMENT}.jpg"
    f.write_bytes(open(made[1], "rb").read())
    jpg, zarr = export.export(f, str(tmp_path / "out"))
    assert open(jpg, "rb").read() == f.read_bytes() and np.array_equal(export.read_zarr(zarr), cv2.imread(str(f), 0))


def test_wrong_pictures(made, tmp_path):
    f = tmp_path / f"{SEGMENT}.png"
    cv2.imwrite(str(f), made[0])
    with pytest.raises(ValueError, match="lie wrong"):
        export.export(f, str(tmp_path), size=(11180, 17790))
    cv2.imwrite(str(f), np.dstack([made[0]] * 3))
    with pytest.raises(ValueError, match="8-bit grey"):
        export.export(f, str(tmp_path))
    assert main(["export", str(f), str(f), "--out", str(tmp_path)]) == 2 and main(["export"]) == 2


def test_zarr(made):
    zarr = pytest.importorskip("zarr")
    g, im = zarr.open(made[2], mode="r"), made[0]
    for level in range(export.LEVELS):
        assert np.array_equal(g[str(level)][:], im)
        im = export.halve(im)
    assert not os.path.exists(f"{made[2]}/0/1/2")                          # the empty corner


def test_ome_zarr(made):
    pytest.importorskip("ome_zarr")
    from ome_zarr.io import parse_url
    from ome_zarr.reader import Reader
    n = next(iter(Reader(parse_url(made[2]))()))
    assert [a["name"] for a in n.metadata["axes"]] == ["y", "x"] and n.metadata["coordinateTransformations"][1][0]["scale"] == [38.4, 38.4]
    assert np.array_equal(np.asarray(n.data[0]), made[0])


def test_napari(made):
    get = pytest.importorskip("napari_ome_zarr").napari_get_reader
    data, how, kind = get(made[2])(made[2])[0]
    assert kind == "image" and tuple(how["scale"]) == (19.2, 19.2) and np.array_equal(np.asarray(data[0]), made[0])


def test_tensorstore(made):
    ts = pytest.importorskip("tensorstore")
    assert np.array_equal(ts.open(dict(driver="zarr", kvstore=f"file://{made[2]}/0/")).result().read().result(), made[0])


def test_vesuvius(made):
    volume = getattr(pytest.importorskip("vesuvius"), "Volume", None) or pytest.skip("this vesuvius has no Volume; it uses vc_reader")
    v = volume(type="zarr", path=made[2])
    assert np.array_equal(v[:, :], made[0]) and np.array_equal(v[:, :, 1], export.halve(made[0]))


def test_vc_reader(made, tmp_path, monkeypatch):
    """vc_reader is the library VC3D itself reads files, its cache folder and the catalog with."""
    pytest.importorskip("vc_reader")
    from vc_reader import _reader, images, reader
    assert np.array_equal(np.asarray(reader.ZarrReader.open(made[2], level=1)[:, :]), export.halve(made[0]))
    monkeypatch.setenv("VC3D_CONFIG_DIR", str(tmp_path))
    for name, text in (("VC3D.ini", f"[other]\nremote_cache_dir=/no\n[viewer]\na=1\nremote_cache_dir={tmp_path}/ini\n"), ("cache.json", json.dumps(dict(version=1, root=f"{tmp_path}/json")))):
        (tmp_path / name).write_text(text)
        assert export.cache_root() == _reader.selected_vc3d_cache_root()
    f = export.show_in_vc3d(made[1], SEGMENT)
    url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" + export.place(SEGMENT, export.THEIRS)
    assert f == _reader.decoded_cache_path(_reader.selected_vc3d_cache_root(), url)
    assert np.asarray(images.read(f, page=0)).shape == made[0].shape
    export.undo_in_vc3d(SEGMENT)
    assert not os.path.exists(f)


def test_labels(tmp_path):
    im = np.full((64, 64), 36, np.uint8)
    im[:, 16:32], im[:, 32:48], im[:, 48:] = 235, 120, 0                    # blank, sure ink, doubtful, no papyrus
    cv2.imwrite(str(tmp_path / "p.png"), im)
    ink, judged = (export.read_zarr(f) for f in export.labels(tmp_path / "p.png", str(tmp_path), SEGMENT))
    assert (ink[:, 16:32] == 255).all() and not ink[:, :16].any() and not ink[:, 32:].any()
    assert (judged[:, :32] == 255).all() and not judged[:, 32:].any()

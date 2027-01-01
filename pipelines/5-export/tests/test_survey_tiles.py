"""survey_tiles.py: the PMTiles file against the specification, halving, and a small survey from end to end."""
import gzip
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import survey_tiles as st


def read_varint(f):
    n = shift = 0
    while True:
        b = f.read(1)[0]
        n |= (b & 127) << shift
        shift += 7
        if b < 128:
            return n


def entries(data):
    f = io.BytesIO(gzip.decompress(data))
    n = read_varint(f)
    ids, last = [], 0
    for _ in range(n):
        last += read_varint(f)
        ids.append(last)
    runs = [read_varint(f) for _ in range(n)]
    lengths = [read_varint(f) for _ in range(n)]
    offsets = []
    for i in range(n):
        v = read_varint(f)
        offsets.append(offsets[-1] + lengths[i - 1] if v == 0 else v - 1)
    return list(zip(ids, offsets, lengths, runs))


def tiles_of(path):
    raw = Path(path).read_bytes()
    root_at, root_n, _, _, leaf_at, _, body, _ = (int.from_bytes(raw[8 + 8 * i:16 + 8 * i], "little") for i in range(8))
    assert raw[:8] == b"PMTiles\x03" and root_at + root_n <= 16384
    todo, out = entries(raw[root_at:root_at + root_n]), {}
    for tid, off, n, run in todo:
        for t, o, m, r in ([(tid, off, n, run)] if run else entries(raw[leaf_at + off:leaf_at + off + n])):
            assert r == 1
            out[t] = raw[body + o:body + o + m]
    return out


def test_tile_ids_of_the_specification():
    assert [st.tile_id(*t) for t in ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 0))] == [0, 1, 2, 3, 4, 5]
    assert st.tile_id(12, 3423, 1763) == 19078479
    assert sorted(st.tile_id(3, x, y) for x in range(8) for y in range(8)) == list(range(21, 85))


@pytest.mark.parametrize("side", [4, 128])  # the second needs leaf directories
def test_every_tile_comes_back(tmp_path, side):
    tiles = {(9, x, y): f"{x}/{y}" for x in range(side) for y in range(side)}
    st.write_pmtiles(tmp_path / "a.pmtiles", tiles, lambda k: k.encode() * (1 + len(k) % 3), (7, 47, 8, 48), 9, 9, {})
    back = tiles_of(tmp_path / "a.pmtiles")
    assert back == {st.tile_id(*t): k.encode() * (1 + len(k) % 3) for t, k in tiles.items()}


def test_halving_does_not_mix_in_the_empty_side():
    a = np.zeros((2, 4, 4), np.uint8)
    a[:, 0] = a[:, 2] = a[:, 3] = (200, 100, 50, 255)
    assert st.halve(a)[0, 0, :3].tolist() == [200, 100, 50] and st.halve(a)[0, 0, 3] == 128
    assert st.halve(a)[0, 1].tolist() == [200, 100, 50, 255]


def test_panels_stay_off_the_image_and_off_each_other():
    street = np.zeros((200, 200), int)
    street[80:120] = 1  # 40 m wide
    table = np.zeros((201, 201), int)
    table[1:, 1:] = street.cumsum(0).cumsum(1)
    signs = [(100 + i, -100, [("DE:274.1", False, False)] * (1 + i % 3)) for i in range(12)]
    placed = st.place(signs, (table, 0, 0, 1, 1), 0.2)
    boxes = []
    for x, y, px, py, codes in placed:
        w, h = (v * 0.2 for v in st.panel(len(codes)))
        assert py - h >= -80 or py + h <= -120
        assert all(px + w <= a or px - w >= c or py + h <= b or py - h >= d for a, b, c, d in boxes)
        boxes.append((px - w, py - h, px + w, py + h))
    assert len(boxes) == 12


@pytest.mark.skipif(not shutil.which("gdal_translate") or not shutil.which("resvg"), reason="needs GDAL and resvg")
def test_a_small_survey(tmp_path, monkeypatch):
    def mosaic(name, x, colour):
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
                tmp_path / name, "w", driver="GTiff", width=400, height=400, count=3, dtype="uint8", crs="EPSG:25832",
                transform=rasterio.Affine(0.05, 0, x, 0, -0.05, 5276000)) as d:
            d.write(np.broadcast_to(np.array(colour, np.uint8)[:, None, None], (3, 400, 400)))
            d.write_mask(np.arange(400)[None].repeat(400, 0) < 300)
        return str(tmp_path / name)
    a, b = mosaic("a.tif", 402000, (200, 0, 0)), mosaic("b.tif", 402010, (0, 0, 200))  # b covers the right part of a
    lon, lat = rasterio.warp.transform("EPSG:25832", "EPSG:4326", [402005], [5275990])
    sign = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon[0], lat[0]]}, "properties": {"traffic_sign": "DE:999"}}
    (tmp_path / "s.geojson").write_text(json.dumps({"features": [sign]}))
    monkeypatch.setattr(sys, "argv", ["x", "--mosaics", a, b, "--signs", str(tmp_path / "s.geojson"), "--out", str(tmp_path / "o/all"), "--jobs", "1"])
    assert st.main() == 0
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["all-signs.pmtiles", "all-signs.tif", "all.pmtiles", "all.tif"]
    for name, red_at_sign in (("all.tif", True), ("all-signs.tif", False)):
        with rasterio.open(tmp_path / "o" / name) as d:
            at = lambda x, y: next(d.sample([(x, y)]))
            assert at(402012, 5275985)[2] > 150 and at(402001, 5275985)[0] > 150  # the later mosaic on top
            assert (at(402005, 5275990)[0] > 150) == red_at_sign  # a blue dot at the position
            assert next(d.sample([(402027, 5275985)], masked=True)).mask.all()
    plain, signs = tiles_of(tmp_path / "o/all.pmtiles"), tiles_of(tmp_path / "o/all-signs.pmtiles")
    assert set(plain) <= set(signs) and plain != signs
    im = np.asarray(Image.open(io.BytesIO(plain[max(plain)])))
    assert im.shape == (512, 512, 4)


@pytest.mark.skipif(not shutil.which("gdal_translate"), reason="needs GDAL")
def test_cars_on_a_finished_image(tmp_path, monkeypatch):
    image = tmp_path / "town.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
            image, "w", driver="GTiff", width=400, height=400, count=3, dtype="uint8", crs="EPSG:25832",
            transform=rasterio.Affine(0.05, 0, 402000, 0, -0.05, 5276000)) as d:
        d.write(np.full((3, 400, 400), 120, np.uint8))
        d.write_mask(np.full((400, 400), 255, np.uint8))

    def ring(x, y):
        corners = [(x, y), (x + 4, y), (x + 4, y + 2), (x, y + 2), (x, y)]
        return [list(p) for p in zip(*rasterio.warp.transform("EPSG:25832", "EPSG:4326", *zip(*corners)))]
    cars = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring(x, 5275990)]}, "properties": {"certain": sure, **more}}
            for x, sure, more in ((402003, True, {}), (402012, False, {}), (402030, True, {}), (402007.5, False, {"driving": True}))]  # the last one stands beside the image
    visit = {"type": "Feature", "geometry": {"type": "Point", "coordinates": ring(402010, 5275984)[0]}, "properties": {"visit": "So 27.09. 9:10"}}
    (tmp_path / "c.geojson").write_text(json.dumps({"features": [*cars, visit]}))
    monkeypatch.setattr(sys, "argv", ["x", "--mosaics", str(image), "--finished", "--cars", str(tmp_path / "c.geojson"), "--out", str(tmp_path / "o/town"), "--jobs", "1"])
    assert st.main() == 0
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["town-cars.pmtiles"]  # the image itself is not written again
    tiles = tiles_of(tmp_path / "o/town-cars.pmtiles")

    def colour(x, y, z=20):
        mx, my = (v[0] for v in rasterio.warp.transform("EPSG:25832", "EPSG:3857", [x], [y]))
        px, py = ((mx + st.HALF) / (2 * st.HALF) * 2 ** z, (st.HALF - my) / (2 * st.HALF) * 2 ** z)
        im = np.asarray(Image.open(io.BytesIO(tiles[st.tile_id(z, int(px), int(py))])).convert("RGBA")).astype(int)
        return im[int(py % 1 * 512), int(px % 1 * 512)]
    blue, orange, beside, ground = colour(402005, 5275991), colour(402014, 5275991), colour(402032, 5275991), colour(402009, 5275997)
    assert blue[2] > blue[0] + 40 and orange[0] > orange[2] + 40 and abs(ground[0] - ground[2]) < 10
    assert beside[2] > beside[0] + 40 and 0 < beside[3] < 200  # see-through where there is no image
    assert min(colour(402010, 5275984.35)[:3]) > 200  # the label
    inside = colour(402010, 5275991)
    edge = max((colour(402010, 5275990 + d / 50) for d in range(-5, 6)), key=lambda c: min(c[:3]))
    assert abs(inside[0] - inside[2]) < 10 and max(inside[:3]) < 150 and min(edge[:3]) > 170  # may have been driving: a white outline only

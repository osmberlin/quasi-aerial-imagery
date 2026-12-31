#!/usr/bin/env python3
"""Writes the made-up archives of the tests into src/test/resources/pmtiles.

Needs only Python and cwebp. No photo is used: each tile has one colour, made of its zoom, column and row, and its
right half is see-through. Written without the plugin's code, so that a mistake there is found.
"""
import gzip, json, pathlib, struct, subprocess, tempfile, zlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "src/test/resources/pmtiles"
WEST, SOUTH, EAST, NORTH = 7.639, 47.593, 7.709, 47.648
SIZE = 512
LEAF_SIZE = 8


def hilbert(z, x, y):
    """Position on the curve, from the four quadrants inwards"""
    if z == 0:
        return 0
    half = 1 << (z - 1)
    right, lower = x >= half, y >= half
    x, y = x % half, y % half
    if not right and not lower:
        return hilbert(z - 1, y, x)
    if not right:
        return half * half + hilbert(z - 1, x, y)
    if lower:
        return 2 * half * half + hilbert(z - 1, x, y)
    return 3 * half * half + hilbert(z - 1, half - 1 - y, half - 1 - x)


def tile_id(z, x, y):
    return sum(4 ** i for i in range(z)) + hilbert(z, x, y)


def colour(z, x, y):
    return (z * 12, x * 37 % 256, y * 53 % 256)


def png(rgb):
    row = b"\0" + bytes((*rgb, 255)) * (SIZE // 2) + bytes(4) * (SIZE // 2)
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * SIZE, 9)) + chunk(b"IEND", b""))


def webp(rgb, lossy):
    with tempfile.TemporaryDirectory() as folder:
        source, target = pathlib.Path(folder, "a.png"), pathlib.Path(folder, "a.webp")
        source.write_bytes(png(rgb))
        subprocess.run(["cwebp", "-quiet", *(["-q", "90"] if lossy else ["-lossless"]), source, "-o", target], check=True)
        return target.read_bytes()


def varint(n):
    out = b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def directory(entries):
    """entries: (id, run, offset, length)"""
    out, last = varint(len(entries)), 0
    for entry in entries:
        out += varint(entry[0] - last)
        last = entry[0]
    out += b"".join(varint(e[1]) for e in entries) + b"".join(varint(e[3]) for e in entries)
    for i, (_, _, offset, _) in enumerate(entries):
        behind = i > 0 and offset == entries[i - 1][2] + entries[i - 1][3]
        out += varint(0 if behind else offset + 1)
    return gzip.compress(out, mtime=0)


def archive(entries, data, tile_type, zooms, metadata, leaves):
    leaf_bytes = b""
    if leaves:
        root = []
        for start in range(0, len(entries), LEAF_SIZE):
            leaf = directory(entries[start:start + LEAF_SIZE])
            root.append((entries[start][0], 0, len(leaf_bytes), len(leaf)))
            leaf_bytes += leaf
    else:
        root = entries
    root_bytes, meta = directory(root), gzip.compress(json.dumps(metadata).encode(), mtime=0)
    at_meta = 127 + len(root_bytes)
    at_leaves = at_meta + len(meta)
    at_tiles = at_leaves + len(leaf_bytes)
    e7 = lambda *values: struct.pack("<%di" % len(values), *(round(v * 1e7) for v in values))
    header = (b"PMTiles\x03" + struct.pack("<11Q", 127, len(root_bytes), at_meta, len(meta), at_leaves, len(leaf_bytes),
              at_tiles, len(data), len(entries), len(entries), len(entries))
              + bytes([1, 2, 1, tile_type, *zooms]) + e7(WEST, SOUTH, EAST, NORTH) + bytes([zooms[0]])
              + e7((WEST + EAST) / 2, (SOUTH + NORTH) / 2))
    assert len(header) == 127
    return header + root_bytes + meta + leaf_bytes + data


def grid(z):
    import math
    side = 1 << z
    column = lambda lon: int((lon + 180) / 360 * side)
    row = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * side)
    return [(z, x, y) for x in range(column(WEST), column(EAST) + 1) for y in range(row(NORTH), row(SOUTH) + 1)]


OUT.mkdir(parents=True, exist_ok=True)
tiles = sorted((t for z in range(10, 16) for t in grid(z)), key=lambda t: tile_id(*t))
hole = [t for t in tiles if t[0] == 15][10]
tiles.remove(hole)
twin = next(i for i in range(len(tiles) - 1) if tile_id(*tiles[i]) + 1 == tile_id(*tiles[i + 1]) and tiles[i][0] == 14)
entries, data, expected = [], b"", []
for i, tile in enumerate(tiles):
    if i == twin + 1:
        # the same image as the tile before: one entry with a run of two
        entries[-1] = (entries[-1][0], 2, *entries[-1][2:])
        expected.append((*tile, *colour(*tiles[twin])))
        continue
    image = webp(colour(*tile), lossy=i == 0)
    entries.append((tile_id(*tile), 1, len(data), len(image)))
    data += image
    expected.append((*tile, *colour(*tile)))
expected.append((*hole, -1, -1, -1))
(OUT / "raster.pmtiles").write_bytes(archive(entries, data, 4, (10, 15),
    {"name": "Made-up tiles", "attribution": "nobody", "type": "overlay"}, leaves=True))
(OUT / "raster.txt").write_text("# zoom column row red green blue of the left half; -1: the archive has no such tile\n"
    + "".join(" ".join(map(str, e)) + "\n" for e in expected))
(OUT / "vector.pmtiles").write_bytes(archive([(0, 1, 0, 4)], b"\x1a\x02\x78\x02", 1, (0, 0), {"name": "Vector"}, leaves=False))
print(len(tiles), "tiles,", (OUT / "raster.pmtiles").stat().st_size, "bytes")

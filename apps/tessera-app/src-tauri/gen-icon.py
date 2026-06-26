#!/usr/bin/env python3
"""Generate app-icon.png (1024x1024 RGBA) — a tessera mosaic motif, no deps."""
import struct, zlib

S = 1024
BG = (15, 17, 21)          # --bg
TILES = [                  # accent palette, varying weight
    (91, 140, 255), (70, 201, 139), (91, 140, 255),
    (40, 52, 78), (91, 140, 255), (70, 201, 139),
]

px = bytearray()
N = 6                       # 6x6 mosaic
cell = S // N
gap = max(2, cell // 12)
inset = S // 10             # margin so tiles sit in a rounded field

def tile_color(gx, gy):
    # diagonal-ish gradient pick, a couple of empty cells for rhythm
    if (gx + gy) % 5 == 0:
        return None
    return TILES[(gx * 2 + gy * 3) % len(TILES)]

for y in range(S):
    px.append(0)            # filter byte: none
    for x in range(S):
        r, g, b = BG
        a = 255
        if inset <= x < S - inset and inset <= y < S - inset:
            fx = x - inset
            fy = y - inset
            field = S - 2 * inset
            c = field // N
            gx, gy = fx // c, fy // c
            ix, iy = fx % c, fy % c
            if c - gap > ix >= gap and c - gap > iy >= gap and gx < N and gy < N:
                col = tile_color(gx, gy)
                if col:
                    r, g, b = col
        px += bytes((r, g, b, a))

def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff))

ihdr = struct.pack(">IIBBBBB", S, S, 8, 6, 0, 0, 0)   # 8-bit RGBA
out = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
       chunk(b"IDAT", zlib.compress(bytes(px), 9)) + chunk(b"IEND", b""))

with open("app-icon.png", "wb") as f:
    f.write(out)
print("wrote app-icon.png", len(out), "bytes")

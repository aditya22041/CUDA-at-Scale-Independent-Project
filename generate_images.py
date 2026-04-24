#!/usr/bin/env python3
"""Generate 256 test grayscale PNG images for batch processing."""
import struct, zlib, os, math

def create_png(w, h, pixels, filename):
    def chunk(ct, data):
        c = ct + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    raw = b''
    for y in range(h):
        raw += b'\x00'
        for x in range(w):
            raw += struct.pack('B', pixels[y * w + x])
    with open(filename, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' +
                chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0)) +
                chunk(b'IDAT', zlib.compress(raw)) +
                chunk(b'IEND', b''))

os.makedirs('data/input', exist_ok=True)
seed = 42
count = 0

for idx in range(256):
    w, h = 128, 128
    pixels = []
    pattern = idx % 4
    for y in range(h):
        for x in range(w):
            if pattern == 0:  # gradient
                v = int(255 * ((x + idx) % w) / (w - 1))
            elif pattern == 1:  # checkerboard
                bs = 8 + (idx % 16)
                v = 200 if ((x // bs) + (y // bs)) % 2 == 0 else 55
            elif pattern == 2:  # circles
                cx, cy = w // 2, h // 2
                r = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                v = int(127 + 127 * math.sin(r * 0.1 + idx * 0.1))
                v = max(0, min(255, v))
            else:  # noise
                seed = (seed * 1103515245 + 12345 + idx) & 0x7fffffff
                v = seed % 256
            pixels.append(v)
    fname = f'data/input/img_{idx:03d}.png'
    create_png(w, h, pixels, fname)
    count += 1

print(f'Generated {count} images in data/input/')

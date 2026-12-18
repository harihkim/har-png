# Independent checks of every pngtest output: PNG chunk CRCs, one zlib stream with nothing after it
# (Python zlib), exact filtered length, IHDR colour type, and Pillow pixels == the raw RGB/RGBA the
# encoder was given (RGBA: including the colour hidden under alpha 0). Manifest: png rgb w h [channels].
import sys, struct, zlib, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
ok = bad = 0
for line in open(sys.argv[1]):
    f = line.rstrip('\n').split('\t'); png_path, rgb_path = f[0], f[1]
    w, h, c = int(f[2]), int(f[3]), int(f[4]) if len(f) > 4 else 3
    errs = []
    b = open(png_path, 'rb').read()
    if b[:8] != b'\x89PNG\r\n\x1a\n': errs.append('signature')
    pos, idat, types = 8, b'', []
    while pos < len(b):
        n = struct.unpack('>I', b[pos:pos+4])[0]; t = b[pos+4:pos+8]; d = b[pos+8:pos+8+n]
        if zlib.crc32(t + d) != struct.unpack('>I', b[pos+8+n:pos+12+n])[0]: errs.append(f'crc {t}')
        types.append(t); idat += d if t == b'IDAT' else b''; pos += 12 + n
    if b[24:26] != bytes([8, 6 if c == 4 else 2]): errs.append(f'IHDR depth/colour {b[24]}/{b[25]}')
    if types[0] != b'IHDR' or types[-1] != b'IEND': errs.append('chunk order')
    if (idat[0] * 256 + idat[1]) % 31 != 0 or idat[0] & 0x0f != 8: errs.append('zlib header')
    z = zlib.decompressobj()
    try:
        raw = z.decompress(idat) + z.flush()
        if not z.eof: errs.append('zlib stream not terminated')
        if z.unused_data: errs.append(f'{len(z.unused_data)} bytes after zlib stream')
        if len(raw) != h * (c * w + 1): errs.append(f'filtered length {len(raw)}')
        if any(raw[y * (c * w + 1)] > 4 for y in range(h)): errs.append('filter type')
    except zlib.error as e: errs.append(f'zlib: {e}')
    try:
        px = np.asarray(Image.open(png_path).convert('RGBA' if c == 4 else 'RGB')).tobytes()
        if px != open(rgb_path, 'rb').read(): errs.append('Pillow pixels differ')
    except Exception as e: errs.append(f'Pillow: {e}')
    if errs: bad += 1; print('FAIL', png_path, errs)
    else: ok += 1
print(f'verify_corpus: {ok} passed, {bad} failed (zlib {zlib.ZLIB_RUNTIME_VERSION}, Pillow {Image.__version__})')

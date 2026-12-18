# Decode every encoder's output with Pillow (independent zlib inflate) and compare pixels (RGB, or RGBA
# for transparent posters) to the reference encoder's: the png crate, else the CPU zlib path.
import numpy as np, glob, os, sys
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
d = sys.argv[1]
for stem in sorted({f.rsplit('_', 1)[0] for f in glob.glob(f'{d}/*_crate.png') + glob.glob(f'{d}/*_cpu.png')}):
    rm = 'crate' if os.path.exists(f'{stem}_crate.png') else 'cpu'
    im = Image.open(f'{stem}_{rm}.png'); mode = 'RGBA' if im.mode == 'RGBA' else 'RGB'
    ref = np.asarray(im.convert(mode))
    line = [os.path.basename(stem), f"{rm} {mode} {os.path.getsize(f'{stem}_{rm}.png')/1e6:.2f} MB"]
    for m in ('cpu', 'gpu-lz', 'gpu'):
        f = f'{stem}_{m}.png'
        if m == rm or not os.path.exists(f): continue
        a = np.asarray(Image.open(f).convert(mode))
        same = a.shape == ref.shape and np.array_equal(a, ref)
        line.append(f"{m} {os.path.getsize(f)/1e6:.2f} MB {'identical' if same else 'MISMATCH'}")
    print(' | '.join(line), flush=True)

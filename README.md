# har-png

[![CI](https://github.com/harihkim/har-png/actions/workflows/ci.yml/badge.svg)](https://github.com/harihkim/har-png/actions/workflows/ci.yml)

A PNG encoder whose whole pipeline (row filtering, filter choice, Deflate, stream layout, Adler-32)
runs as CUDA kernels written in Rust with [cuda-oxide](https://github.com/NVIDIA/cuda-rust). The
host only adds the zlib header and trailer, writes the PNG chunks and computes the CRC-32.

**Status: research code, not a library yet.** It works and is tested, but it still lives inside a
poster renderer, has no safe API, and needs the cuda-oxide toolchain. [ROADMAP.md](ROADMAP.md)
has the plan to turn it into a crate, and [docs/REVIEW_REPORT.md](docs/REVIEW_REPORT.md) has the
full design and the evidence.

## What it does well

Measured on an NVIDIA L4, encoding a 4961×7016 RGB poster (A2 at 300 dpi, 104 MB of filtered data):

| encoder | time | size |
|---|---|---|
| `png` crate 0.18, default, 1 thread (CPU) | ~5.4 s | 23.70 MB |
| filter + zlib level 6, 12 threads (CPU) | ~0.9 s | 23.70 MB |
| `png` crate Fastest (CPU) | 0.25 s | 31.23 MB |
| **har-png on the GPU** | **~36 ms** (51 ms with dither and launches) | **21.81 MB** |

- 8-bit RGB and RGBA (colour types 2 and 6).
- Output is smaller than zlib level 6 on all four test posters, both RGB and RGBA.
- 1452 of 1452 test images decode pixel-identical with the `png` crate and with Pillow.
- compute-sanitizer racecheck, synccheck, initcheck and memcheck are clean on the default path.
- Video frames: `png_deflate_coop` compresses a batch of frames in one launch. On 2520 frames of
  1920×1080 RGBA motion-graphics overlays, batches of 16 cut deflate from 2.4–3.2 to 0.7–1.6 ms per
  frame, and har-png's GPU work to 1.3–2.6 ms per frame (≈ 380–770 frames/s), with byte-identical
  output ([evidence/batch_overlay.log](evidence/batch_overlay.log)).

## Known weakness

On flat content such as screenshots and UI, output is about **1.9× larger than zlib** (0.15 MB
vs 0.08 MB on a 1920×1080 synthetic UI image). The fast path encodes only Huffman codes and short
runs. It does no LZ77 search, which is what wins on that content. [ROADMAP.md](ROADMAP.md) has the
plan to fix it.

## How it works, briefly

1. `png_filter_rows`: one block per row picks a filter (libpng's rule, then a cost-aware
   re-choice from a residual histogram).
2. `png_deflate_coop`: one 128-thread block per 60 KiB section. Each block builds one dynamic
   Huffman block (or stored, if smaller), ending with a sync flush so the sections concatenate.
   A grid of k × nch blocks compresses k filtered images stored back to back in one launch; a
   single 1080p frame is only ~136 blocks (about a fifth of an L4), so batching frames fills the GPU.
3. `png_offsets` and `png_gather`: section sizes become offsets, the Adler-32 checksums are
   combined, and the sections are packed back to back.
4. The host downloads through pinned memory and writes the file.

## Layout

```
src/pngenc.rs           shared core (no_std style): filters, cost model, Huffman, block planning,
                        bit writers, Adler-32. Compiled into the GPU kernels and the CPU bench.
src/pngenc_host.rs      CPU reference encoders, zlib/PNG framing, file writer
src/math_gpu/           the cuda-oxide crate the encoder lives in today (a poster renderer)
  simt/src/main.rs      device code; the PNG kernels are png_filter_rows, png_deflate_coop,
                        png_offsets, png_gather (plus legacy kernels)
  src/main.rs           host code: corpus test (run_pngtest) and the poster PNG path
src/cpu_bench/          CPU-only crate: bench (src/bin/pngbench.rs) and tests (tests/core.rs)
scripts/                the exact runs behind evidence/, plus verifiers and VM setup
evidence/               logs: corpus, sanitizers, A/B timings, CPU bench output
docs/REVIEW_REPORT.md   design, invariants, known issues, open questions
ROADMAP.md              what to do next
CONTRIBUTING.md         how to test and send changes
```

## Try it without a GPU

The CPU bench builds the same core and compares it with zlib and the `png` crate. Every output is
decoded and checked against the input.

```bash
cd src/cpu_bench && cargo build --release
```

```bash
mkdir -p /tmp/out && target/release/pngbench ../../evidence/ui_synthetic.png /tmp/out
```

The input must be an 8-bit RGB PNG. To run the tests (invariants and encode/decode round
trips), from the same `src/cpu_bench` folder:

```bash
cargo test --release
``` GPU build steps are in section 11 of
[docs/REVIEW_REPORT.md](docs/REVIEW_REPORT.md).

## Licence

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  https://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or https://opensource.org/licenses/MIT)

at your option.

Two functions are ported from miniz (MIT) and zlib (zlib licence); their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.

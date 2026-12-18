# GPU PNG encoder in Rust (cuda-oxide): review package

Status as of 2026-12-18. This bundle has the full source, test harnesses, the test logs, and this
report. It is for an independent review before the encoder is cleaned up and open-sourced.
Everything was run on a Google Colab **NVIDIA L4** (sm_89, driver 580.82.07, CUDA 13.3,
compute-sanitizer 2026.2.1) unless it says "CPU", which means a 4-core x86 container.

**What we want from the reviewer** (details in section 9):
1. Look for correctness bugs in the deflate bitstream assembly and the kernels' shared-memory and
   atomics protocol.
2. Check the claims against the evidence in `evidence/`.
3. Judge the known issues in section 7: severity, and anything we missed.
4. Critique the open-source plan in section 10: API, crate split, licensing and attribution.

---------------------------------------------------------------------------------------------
## 1. Summary

**What it is.** It is a PNG encoder (8-bit RGB and RGBA, colour types 2 and 6) whose whole
pipeline runs as CUDA kernels written in Rust with NVIDIA's **cuda-oxide** (a rustc codegen
backend that emits PTX). The pipeline is: row filtering, filter selection, Deflate, the stream
layout and the Adler-32 checksum. The host only does the following:
- adds the 2-byte zlib header and the 6-byte trailer;
- writes the IHDR, IDAT and IEND chunks;
- computes the CRC-32 (with crc32fast).

**What the "GPU" path does.** It is block-cooperative, does no hashing, and encodes Huffman
codes plus short runs:
- The filtered stream is split into 60 KiB sections, and each section gets one 128-thread block.
- Each section becomes one dynamic-Huffman Deflate block, falling back to a stored block if that
  is smaller. Its tokens are literals plus run matches at distances 1..4: runs of one repeated
  byte, and runs of repeated 3- or 4-byte pixels.
- Each section ends byte-aligned with an empty stored block (a zlib sync flush). The sections can
  therefore simply be concatenated (the pigz approach).

**Headline numbers** for an A2 poster at 300 dpi (4961×7016 RGB, 104.4 MB filtered stream):

| encoder | time | size (Thomas) |
|---|---|---|
| `png` crate 0.18, default, 1 thread (CPU) | ~5.4 s encode (6.3 s incl. its own dither) | 23.70 MB |
| filter + zlib level 6 (flate2/zlib-rs), 12 threads, sync-flushed bands (CPU) | ~0.9 s | 23.70 MB |
| `png` crate Fastest / Fast (fdeflate, 1 thread, CPU) | 0.25 / 0.28 s | 31.23 / 30.66 MB |
| **this encoder, GPU (L4)** | **filter 3.3 ms + deflate 30 ms + sizes/gather/download 2.4 ms ≈ 36 ms** (51 ms incl. dither + launch overhead) | **21.81 MB** |

**Sizes against zlib level 6 on all four posters:**

| poster | GPU | zlib L6 |
|---|---|---|
| Lorenz | 31.19 MB | 31.31 MB |
| Aizawa | 25.61 MB | 26.84 MB |
| Thomas | 21.81 MB | 23.70 MB |
| Halvorsen | 24.17 MB | 26.39 MB |

The same holds for RGBA, compared with the CPU zlib level 6 path in the same run:

| transparent poster | GPU | zlib L6 |
|---|---|---|
| Lorenz | 14.46 MB | 14.49 MB |
| Thomas | 5.47 MB | 5.71 MB |

**The most important caveat (measured).** The "LZ77 doesn't pay" finding holds for grainy,
dithered or photographic content. On flat, screenshot-like content it is wrong. On a synthetic
1920×1080 UI image, the default GPU mode produces **0.15 MB against zlib's 0.08 MB (≈1.9×
larger)**, while our own LZ77 configuration matches zlib. Evidence:
`evidence/cpu_bench_ui_synthetic.txt`. A general-purpose library needs a content-adaptive mode
(section 7, H1).

**Correctness evidence** (section 5):
- 1,452 GPU encodes (242 synthetic RGB and RGBA images × 6 encoder configurations) decode
  byte-exact with the `png` crate. An independent Python check also passes on all of them: chunk
  CRCs, IHDR, one terminated zlib stream with no trailing bytes, and Pillow pixels.
- On real posters, the output is pixel-identical to the `png` crate (RGB) and to the CPU zlib
  path (RGBA) within the same process.
- compute-sanitizer: racecheck, synccheck and initcheck report 0 errors. memcheck reports 0 errors
  with stream-ordered-allocation tracking off.

---------------------------------------------------------------------------------------------
## 2. Bundle map

```
docs/REVIEW_REPORT.md            this file (paths in it are relative to the repo root)
src/pngenc.rs          (571 l.)  shared core, `core`-only: compiled into the GPU kernels AND the CPU harness
src/pngenc_host.rs     (119 l.)  host helpers: CPU reference encoders (rayon), zlib/PNG framing, file writer
src/math_gpu/                    the cuda-oxide crate the encoder currently lives in (a poster renderer)
  Cargo.toml, simt/Cargo.toml    host crate + device crate (relative path deps into the cuda-rust monorepo)
  simt/src/main.rs     (550 l.)  device code: PNG kernels at lines 203-548 (rest = particle/poster kernels)
  src/main.rs          (611 l.)  host: run_pngtest (l. 106-238), poster PNG path (l. 286-335, 391-525)
  field.rs, poster_layout.rs     poster maths/layout; only `rnd`/`clampf` (field.rs) are used by pack_rgb(a)
src/cpu_bench/                   CPU-only crate: builds the shared core without any GPU (`cargo build --release`)
  src/bin/pngbench.rs            encoder comparison on any RGB8 PNG; decodes and checks every output
scripts/                         VM scripts used to produce evidence/ (rgba.sh, ab.sh, mc.sh, alpha2.sh),
                                 verify_corpus.py, verify.py, vm_setup.sh (toolchain install)
evidence/                        logs + CPU bench outputs referenced below; ui_synthetic.png (test image)
```

**Where the code is** in `src/pngenc.rs`:

| line | function | what it does |
|---|---|---|
| 48 | `pe_filter_row` | libpng's min-sum-of-\|signed residual\| choice |
| 75 | `pe_filter_row_mode` | modes 0-4 fixed, 5 libpng's rule, 6 cost-aware |
| 103 | `pe_log2_q4` | integer log2, Q4 fixed point |
| 115 | `pe_cost_from_hist` | per-byte cost table from a residual histogram |
| 127 / 139 | `pe_adler` / `pe_adler_combine` | Adler-32, and zlib's combine |
| 173 | `pe_huff_lengths` | length-limited Huffman code lengths (miniz port) |
| 238 | `pe_codes` | canonical codes, bit-reversed |
| 355 | `pe_block_plan` | code lengths, RLE of the code lengths, exact header and data bit counts |
| 426 | `pe_block_header` | writes the dynamic-block header |
| 440 / 449 | `pe_tok_bits` / `pe_put_tok` | bit cost of a token / writes a token |
| 471 | `pe_rle_tok` | the GPU path's parser |
| 497 | `pe_deflate_chunk` | the legacy per-thread LZ77 path, also the CPU reference |

**Kernels** in `src/math_gpu/simt/src/main.rs`:

| line | kernel | what it does |
|---|---|---|
| 21 | `PeBitsOr` | atomic-OR bit writer |
| 206 / 222 | `pack_rgb` / `pack_rgba` | poster-specific dither and pack; not part of the library |
| 243 | `png_filter` | legacy, one thread per row |
| 259 | `png_filter_rows` | one block per row |
| 322 | `png_deflate` | legacy LZ77, one thread per chunk |
| 350 | `png_deflate_coop` | **the default** |
| 490 | `png_offsets` | section sizes → offsets, combined Adler-32 |
| 535 | `png_gather` | packs the sections back to back |

---------------------------------------------------------------------------------------------
## 3. Architecture

### 3.1 Data flow (default path; one CUDA stream; every launch awaited)
```
RGB8/RGBA8 image in device memory (w*h*bpp bytes)
 └─ png_filter_rows mode 5   grid h, block 128   -> raw (h*(1+bpp*w)), global residual histogram (256 u32)
 └─ png_filter_rows mode 6   grid h, block 128   -> raw re-chosen per row by estimated code length
 └─ png_deflate_coop         grid nch, block 128 -> outs[c*(chunk+64)..] segment, meta[2c]=bytes, meta[2c+1]=adler
 └─ png_offsets              grid 1, block 1024  -> offs[c] (exclusive scan), res=[total, adler, bad]
 host: read res (3 words), assert bad == 0 && total <= nch*slot
 └─ png_gather               nch*32 threads      -> dst (contiguous deflate body)
 host: cuMemcpyDtoH -> pinned buffer (2 rotating) -> writer thread: 78 01 | body | 03 00 | adler(BE) in IDAT, CRC, file
```
nch = ceil(total / chunk); chunk = 61440 by default; slot = chunk + 64 (`PE_SLACK`).

Batched frames: filter k images into `raw` back to back (image j at j*total), launch
`png_deflate_coop` once with grid k*nch (block b = image b/nch, section b%nch; sections never span
images and `back` is per image, so each image's bytes equal a single-image launch), then run
`png_offsets` / `png_gather` per image on the meta, offs, outs and dst sub-ranges of image j (offset
j*nch entries / j*nch*slot bytes) with a 4-word res slot each, and read all res slots with one
download. Measured in evidence/batch_overlay.log (2520 overlay frames, byte-identical at k = 1, 8, 16).

### 3.2 Stream format (verify this first)
* zlib header `78 01`: CM=8, CINFO=7 (32 KiB window), FLEVEL=0, FCHECK correct (0x7801 % 31 == 0).
* Each section c is one of:
  * **dynamic:** `BFINAL=0 BTYPE=10`, then HLIT/HDIST/HCLEN and the code-length tables
    (`pe_block_header`), then the tokens, then EOB. It ends with an **empty stored block**
    (`BFINAL=0 BTYPE=00`, pad to a byte, `00 00 FF FF`). The section ends byte-aligned, and its
    byte size is `ceil((hdr+data+3)/8) + 4`, where `hdr` and `data` (including EOB) are exact bit
    counts from `pe_block_plan`.
  * **stored**, if `dynamic_bytes >= len+5`: `00`, LEN, NLEN, then the raw bytes. `len <= 65535`
    is guaranteed by `chunk <= 65535 - 64`, which only the host asserts.
* Final block `03 00`: an empty fixed-Huffman block with BFINAL=1. Then the Adler-32 of the whole
  filtered stream, big-endian, combined from per-thread and per-section values with zlib's
  `adler32_combine`.
* **Matches cross section boundaries on purpose.** Distance-1..4 matches at the start of a
  section refer to the previous section's last bytes. This is valid because a sync flush does not
  reset the 32 KiB window, and those bytes are earlier in the same zlib stream. The first section
  of the image never looks back (`back = start > 0`, plus the `i >= pix` guard).

### 3.3 `png_deflate_coop` (block of `PE_COOP` = 128 threads, one section)
Thread t owns the slice `[t*seg, min((t+1)*seg, len))` with `seg = ceil(len/128)`, which is 480
bytes for 60 KiB. Runs do not cross slice ends. Measured cost: none at two decimals (GPU 21.81 MB =
CPU whole-section parse 21.81 MB).

1. Zero the shared histograms `HL[286]` and `HD[30]`, and zero the output slot
   (`(len+64)/4` words, so the slot must be 4-byte aligned and `chunk % 4 == 0`). Then
   `sync_threads`.
2. Each thread parses its slice with `pe_rle_tok`. Equal consecutive symbols are merged before the
   `BlockAtomicU32::fetch_add`, to reduce atomic contention. Matches at distance d (1..4) count
   toward distance code d-1. Each thread also stores its slice's Adler-32 in `ADL[t]`. Then
   `sync_threads`.
3. Thread 0 runs `pe_block_plan`, which gives exact bit counts, and decides stored vs dynamic. If
   dynamic, it:
   - copies the code lookup tables to shared memory;
   - writes the header at bit 0 and the EOB at bit `hdr+data-len(EOB)` (`PeBitsOr`, atomic OR);
   - ORs `FF FF` into bytes `e+2, e+3` (NLEN of the empty stored block);
   - combines the 128 Adler values;
   - writes `meta` and `MISC[0..2]` (the stored flag and the header bit count). Then `sync_threads`.
4. If stored, every thread copies its slice to `dst+5+j`, thread 0 writes the 5-byte header, and
   the kernel returns. Otherwise:
   - each thread re-parses its slice and sums `pe_tok_bits` into `OFF[t]`; `sync_threads`;
   - thread 0 does an exclusive scan of `OFF[]` starting at `hdr`; `sync_threads`;
   - each thread re-parses and writes its tokens with `PeBitsOr` from its bit offset. Interior
     words are owned by one thread; the two boundary words are shared with the neighbours, which
     is why the slot is zeroed and every write is an atomic OR.
5. **Determinism:** the histogram uses integer atomic adds and all writes are ORs, both
   order-independent. The output is a pure function of the input bytes.

### 3.4 `png_filter_rows` (grid h, block 128: one row per block)
- **Mode 5:** each thread scores all five filters on bytes `t, t+128, ...` with libpng's measure
  (sum of |signed residual|). The five sums meet in shared memory (atomics), and the winner is the
  lowest sum; ties go to the lower filter index, the same rule as `pe_filter_row`. The residuals
  are written out and histogrammed (shared, then global atomics into `hist`, which must be zeroed
  first).
- **Mode 6:** thread 0 builds `cost[256]` from `hist` (`pe_cost_from_hist`: `log2((N+256)/(h_v+1))`
  in Q4, clamped to 1..15 bits). Then the same per-row selection runs with cost sums. Integer-only
  maths, so the GPU result equals the CPU `pe_filter_image_cost` byte for byte; this is checked
  for every corpus image.

### 3.5 `png_offsets` / `png_gather`
- **`png_offsets`:** one block of 1024 threads; each thread handles `ceil(nch/1024)` sections:
  - it sums the sizes, clamping each to `slot` and counting `size == 0 || size > slot` as bad;
  - it combines the Adlers and section lengths;
  - thread 0 scans and combines the 1024 partial results, and the threads then write the offsets;
  - the host reads `[total, adler, bad]`. `nch > 1024` is exercised by the corpus (1919×1079 RGBA
    at 256-byte sections is 32,000 sections).
- **`png_gather`:** 32 threads per section copy `min(size, slot)` bytes, strided byte by byte.

### 3.6 Host side (poster path, `src/math_gpu/src/main.rs`)
* **Device buffers:** cutile `Tensor<f32>` used as untyped storage. u8 and u32 data live in f32
  tensors and are passed as raw `u64` device pointers through
  `AsyncKernelLaunchBuilder::finalize_unchecked`, so argument tuples are **not type-checked**.
* **`pad16()`:** every 1-D allocation is a multiple of 16 elements. `cutile::api::zeros` is a JIT
  kernel specialized on the power-of-two divisibility of each length (1..16). An odd length
  compiled a new variant on first use, which caused a ~165 ms one-off stall. A/B evidence:
  `evidence/ab.log`.
* **Download:** `cuMemcpyDtoH_v2` (synchronous, legacy stream) into one of two
  `cuda_core::PinnedHostBuffer<u8>` of `nch*slot` bytes. The buffers rotate through an mpsc
  channel: the writer thread sends its buffer back once the file is written. It takes 1.7–2.4 ms,
  against 20–58 ms for `to_host_vec` (pageable). This relies on the preceding gather launch having
  been awaited (`DeviceFuture` completes after the GPU work).
* **Memory pool:** `default_mem_pool().set_release_threshold(u64::MAX)`. CUDA's default of 0
  returned freed memory to the driver at every sync, and the next poster's small allocations then
  waited 11–13 ms; with the change they take 0.2–0.3 ms. Evidence: `evidence/alpha2.log`.
  **This changes process-wide behaviour** (see section 7).

### 3.7 Legacy paths still in the tree
- `png_deflate` (`POSTER_PNG=gpu-lz`) is one thread per 8 KiB chunk, using zlib-style hash chains
  with lazy matching, the `TOO_FAR` rule and an optional "prime" dictionary. It is about 3× slower
  and 10–20% bigger on posters.
- `png_filter` is one thread per row. It is used only as a cross-check in `run_pngtest`.
- Both are candidates for removal or a feature gate.

---------------------------------------------------------------------------------------------
## 4. Design decisions and the measurements behind them

| decision | evidence |
|---|---|
| No LZ77 on the default path | Matching costs more bits than it saves on dithered or grainy residuals. Thomas at 8 KiB chunks (CPU): Huffman only 24.57 MB vs hash chains 8/32/128 at 26.31/24.84/24.30 MB. nvCOMP's entropy-only Deflate (algorithm 0) behaved the same way; studied earlier, logs not in this bundle. **Not true for flat content (section 1).** |
| 60 KiB sections | Sweep over 16/32/60 KiB × min run 0/6/8/16 on Thomas: 60 KiB with runs ≥ 8 was best, because bigger sections get better Huffman tables and fewer headers. Must stay ≤ 65535−64 for the stored fallback. |
| Runs ≥ 8 at distance 1, plus repeated pixels at distance bpp (fpng's idea) | Runs: Thomas 24.33 → 22.11 MB (`evidence/cpu_bench_thomas.txt`, `0:3` vs `0:8`). The repeated-pixel runs gave −0.1 to −0.2%. |
| Cost-aware filter selection (2 passes) | −1.0 to −1.6% against libpng's rule, for +1.6 ms on the GPU; Thomas 22.11 → 21.81 MB. A second iteration gives 21.72 MB for 2× the filter time; not adopted. Fixed Up (fpng): 22.81 MB. Fixed Average: 21.95 MB, which is notably close; see Q7 in section 9. |
| Per-section Huffman tables, not one global codebook (fdeflate's idea) | Order-0 entropy bound: per-60 KiB tables 20.19 MB vs one global table 20.93 MB on Thomas. Rejected. |
| nvCOMP as a backend | Rejected. Its raw chunks end with BFINAL=1, so stitching them needs bit-level work, and algorithm 0 is equivalent to ours anyway. |
| Pinned double buffer, pool threshold, `pad16` | A/B logs in `evidence/` (section 6). |

---------------------------------------------------------------------------------------------
## 5. Correctness evidence

1. **Corpus** (`MATH_MODE=pngtest`, `evidence/rgba.log`):
   - Images: 11 sizes (1×1, 1×37, 37×1, 3×5, 17×31, 85×3, 257×259, 1919×1079, 4099×9, 11×2000,
     21845×2) × 11 patterns (solid 0/255, noise, checkers, x/y gradients, diagonal ramp, stripes,
     repeated 7-pixel motif, noise/flat bands, sparse dots) × RGB and RGBA.
   - Alpha cycles through opaque, all-0 with the colour kept underneath, a ramp, binary, and noise.
     That gives 242 images, each encoded with 6 configurations:

     | configuration | section size | runs |
     |---|---|---|
     | coop60k_r8 | 60 KiB | runs ≥ 8 |
     | coop256_r8 | 256 B | runs ≥ 8 |
     | coop4k_huff | 4 KiB | Huffman only |
     | coop1k_r3 | 1 KiB | runs ≥ 3 |
     | lz8k_c8 | 8 KiB, legacy LZ | chain 8 |
     | lz1k_c32_p1k_m6 | 1 KiB, legacy LZ | chain 32, 1 KiB prime, min match 6 |

   - Checks per encode:
     - the GPU block-per-row filter equals the thread-per-row filter (mode 5);
     - the GPU cost filter equals the CPU `pe_filter_image_cost`;
     - the GPU total size and Adler-32 equal values recomputed on the host from `meta`;
     - the `png` crate decodes byte-exact.
   - Result: **1452 identical, 0 failed**.
2. **Independent decoder** (`scripts/verify_corpus.py`, Python zlib and Pillow): it checks the
   signature, every chunk CRC, chunk order, IHDR depth and colour type, the zlib header, a stream
   that terminates with no unused data, the exact filtered length, filter bytes ≤ 4, and that
   Pillow's RGB/RGBA output equals the input bytes. Result: **1452 passed**.
3. **Real images, same process** (`POSTER_PNG=all` and `scripts/verify.py`, `evidence/alpha2.log`):
   - Thomas RGB: the crate, CPU zlib, gpu-lz and GPU outputs all decode to identical pixels.
   - Lorenz and Thomas RGBA: CPU zlib, gpu-lz and GPU outputs are identical.
4. **compute-sanitizer** on the small corpus (154 images × 6 configurations; `evidence/rgba.log`,
   `mc.log`, `san_*.log`, `mc_no.log`):
   - racecheck: 0 hazards. synccheck: 0. initcheck: 0.
   - memcheck with `--track-stream-ordered-races no`: **0 errors** on all kernels.
   - With that tracking on, there are 8,503 reports, all "potentially made before memory is
     allocated", and all in the two **legacy** kernels: `png_deflate` (5,665) and `png_filter`
     (2,838). They concern buffers cuda-async allocated on another stream, with host-side waits
     the tool cannot see. The default path has 0. We consider these false positives of the
     stream-ordered heuristic, but **this is an inference, not a proof**. Please weigh in.
5. **Not done yet:** fuzzing; any GPU other than the L4; differential testing of the coop format
   on the CPU (there is no CPU emulation of `png_deflate_coop`; `pe_deflate_chunk` with
   `max_chain = 0` is the closest reference); images larger than A2.

---------------------------------------------------------------------------------------------
## 6. Performance detail (L4, full-resolution posters, `evidence/alpha2.log`)

GPU path per poster:

| stage | time |
|---|---|
| dither + pack | 2.1 ms |
| filter, two passes | 3.3–4.1 ms |
| deflate | 18.7–30.4 ms |
| offsets + Adler | 0.2–0.3 ms |
| gather | 0.4–0.6 ms |
| download (pinned) | 1.7–2.4 ms |
| CRC + file write (background thread) | 9–19 ms |

A/B runs, two each:

| change | before | after |
|---|---|---|
| `pad16` (`PAD16_OFF=1` vs default), first poster's offsets+Adler | 165.2 / 166.7 ms | 11.6 / 11.8 ms |
| pool threshold (`POSTER_POOL_KEEP=0` vs default), posters 1–3 | 11–13.5 ms | 0.2–0.3 ms |
| pinned vs pageable download | 20–58 ms | 1.7–2.4 ms |

Deflate is now about 80% of the GPU time. `POSTER_RUN=0` (Huffman only) roughly halves it, at
about +1% size.

**The same core on the CPU** (`src/cpu_bench`, 4-core x86 container, rayon, one task per 60 KiB
section; Thomas poster, 104.4 MB filtered stream; `evidence/cpu_bench_thomas.txt`):

| encoder (CPU) | time | size |
|---|---|---|
| ours, cost-aware filter + Huffman/runs ≥ 8 (the GPU default's format) | 359 ms | 21.81 MB |
| ours, libpng filter rule + Huffman/runs ≥ 8 | 377 ms | 22.11 MB |
| filter + zlib level 6 (zlib-rs), 4 threads, sync-flushed bands | 944 ms | 23.70 MB |
| `png` crate Fastest / Fast (fdeflate, 1 thread) | 247 / 277 ms | 31.23 / 30.66 MB |
| `png` crate default (1 thread, measured on the VM) | ~5.4 s | 23.70 MB |

The CPU encoder produces the same stream format as the GPU path, but not byte-identical output:
the GPU parses in 128 slices per section. Sizes agree to 0.01 MB. Every output decodes to
identical pixels. The flat-content caveat (H1) applies equally on the CPU.

---------------------------------------------------------------------------------------------
## 7. Known issues and limitations (self-review; please add to or re-rank)

**High: must fix before a public release**
- **H1. Content sensitivity.** The default mode is ~1.9× larger than zlib level 6 on flat UI or
  screenshot content (measured), and LZ77 is what wins there. It needs a per-section choice, for
  example:
  - (a) a cheap estimate of match potential, such as the share of 4-byte hashes seen before in
    the section, or the ratio of the order-0 entropy bound to the RLE size; or
  - (b) encoding both ways and keeping the smaller section (the slot already allows it, at about
    3× the cost); or
  - (c) a block-cooperative LZ77 path that is fast enough. The legacy one-thread-per-chunk LZ is
    about 100 ms per poster.
- **H2. No safe API.**
  - u8/u32 data is stored in f32 tensors.
  - Raw device pointers go through `finalize_unchecked`, so launch tuples are unchecked.
  - Kernel preconditions are not checked in the kernels, and the poster path asserts only some of
    them: block size = 128 (filter_rows, coop) and 1024 (offsets); `chunk % 4 == 0` (slot word
    alignment for the atomic ORs); `chunk <= 65471`; a zeroed `hist` before mode 5; buffer sizes
    matching w, h and bpp.
  - A library must turn all of these into types and `Result` errors.
- **H3. Size limits are not enforced.**
  - The kernel arguments `total` and the offsets are u32, so the filtered stream and the
    compressed body must be < 4 GiB.
  - `pe_write_png` writes one IDAT and casts its length with `as u32`. A PNG chunk is capped at
    2^31−1 bytes, so an output over 2 GiB would be silently corrupt.
  - Fix: split IDAT, for example every 1 MiB, and use checked conversions and explicit errors.

**Medium**
- **M1. Toolchain and distribution.**
  - It needs the cuda-oxide toolchain: pinned Rust 1.99.1 with `rustc-dev`, LLVM 21, CUDA 13.3,
    and a driver ≥ R580.
  - The crate builds only inside the cuda-rust monorepo's examples directory, because of
    relative path dependencies.
  - It cannot go on crates.io as it is. Options include shipping prebuilt PTX with a thin host
    crate, or waiting for cuda-oxide releases.
- **M2. Hardware coverage.** Tested on sm_89 only. Shared memory per block is about 4 KiB for
  coop and 12 KiB for offsets.
- **M3. Legacy kernels.** They carry the memcheck reports from section 5 and are slower or bigger.
  Remove them or move them behind a feature.
- **M4. Format coverage.** No greyscale, palette, 16-bit or interlaced images. No ancillary chunks
  (pHYs, sRGB, gAMA, iCCP, tEXt). pHYs matters for print, since the 300 dpi is not recorded.
- **M5. Fragile download ordering.** The synchronous legacy-stream `cuMemcpyDtoH` relies on the
  preceding await. Prefer `DeviceBuffer::copy_to_pinned_host_async` on the launch stream with an
  explicit sync.
- **M6. Process-wide pool change.** Setting the default pool's release threshold to `u64::MAX`
  changes behaviour for the whole process. A library should use its own `MemPool`, or make this
  opt-in.

**Low**
- **L1.** Mode 6 recomputes the 256-entry cost table in every block (h times); it should be
  computed once.
- **L2.** `png_gather` copies byte by byte (0.5 ms; could use words or vectors).
- **L3.** Serial thread-0 phases: the Huffman build, the 128-way Adler combine, and offsets'
  1024-way scan. Small in absolute terms, but they serialize every block.
- **L4.** The zlib FLEVEL=0 ("fastest") flag is cosmetic only.
- **L5.** `pe_write_png(path: &str)`: a library should write to `impl Write` and also return
  bytes.
- **L6.** Memory footprint: raw stream + outs (≈ raw) + dst + 2 pinned host buffers (2 × outs) ≈
  3–4× the filtered stream.
- **L7.** Two parses per token stream: histogram, bit count, write is 3 passes over each slice.
  Caching tokens in shared memory was not tried.

**Things that look suspicious but we believe are correct** (please confirm):
- The boundary words in `PeBitsOr`: the slot is zeroed before the first `sync_threads`, and all
  writes are `fetch_or`.
- Back-references across sections (section 3.2).
- The empty-range Adler combine: `adler32_combine(a, 1, 0) == a`.
- `pe_huff_lengths` always assigns at least 2 codes, so an all-literal section gets two dummy
  distance codes of length 1. zlib accepts this.
- EOB placement: the EOB is written at bit `hdr+data−ll[256]`, because `data` already includes it.

---------------------------------------------------------------------------------------------
## 8. Invariants a reviewer can check mechanically
1. `pe_block_plan` returns `hdr + data` equal to the bits actually written by `pe_block_header`
   plus all `pe_put_tok` calls plus the EOB. The coop kernel depends on this for the placement of
   the EOB, the scan and the stored decision.
2. `pe_tok_bits(tk)` equals the bits `pe_put_tok(tk)` writes, for every token `pe_rle_tok` can
   produce: length 3..258 and distance 1..4.
3. Every token from `pe_rle_tok` has `len <= min(258, end-i)` and only reads `src[i-dist ..
   i+len)`. It reads before `src` only when `back` is set (the bytes before the section in the
   same buffer).
4. Section size ≤ slot: dynamic `e+4 < len+5 <= chunk+5 < chunk+64`; stored is `len+5`.
5. The sum of the section sizes equals `res[0]`, which equals the length of the gathered stream.
6. `pe_log2_q4` and `pe_cost_from_hist` are integer-only, so CPU and GPU agree bit for bit.

---------------------------------------------------------------------------------------------
## 9. Questions for the reviewer
1. Is the bit-offset protocol in `png_deflate_coop` sound under the CUDA memory model? Writes
   happen before `sync_threads`, then atomic ORs follow. Is there any word two threads can write
   without an atomic, for example the stored path's byte writes into words that other threads
   zeroed?
2. Is `pe_huff_lengths` a faithful port of miniz's `tdefl_calculate_minimum_redundancy` and
   `tdefl_huffman_enforce_max_code_size`? Check the degenerate cases: 1 or 2 used symbols, all
   frequencies equal, and maxlen 7 for the code-length code.
3. Are there integer-overflow paths? Candidates: `u32` totals, `misc[1] = hdr as u32`, offsets
   `acc += v`, and the filter sums at extreme widths.
4. Are the memcheck "potentially before allocation" reports on the legacy kernels really
   false positives?
5. What is the best design for H1 (adaptive LZ), given 128 threads per section and ~4 KiB of
   shared memory today?
6. API and crate split (section 10): what is missing for a usable library, for example batching
   many images or streaming rows?
7. Is per-row "Average only" (21.95 MB vs our 21.81 MB on Thomas, with no selection pass)
   competitive enough to offer as a fast mode?
8. Licensing and attribution: see section 10.

---------------------------------------------------------------------------------------------
## 10. Open-source plan (proposal)

**Proposed crates** (names to be decided; avoid NVIDIA trademarks in the name):
1. **`*-core`**: `#![no_std]`, no dependencies. It holds what is in `pngenc.rs` now: filters, the
   cost model, Huffman, block planning, the bit writers and Adler-32. It is CPU-testable. It would
   add a **CPU emulation of the coop section format** for differential tests and fuzzing
   (`cargo-fuzz`) without a GPU.
2. **`*-cuda`**: the cuda-oxide device crate (the kernels), plus a host crate with a typed API,
   for example:
   ```rust
   let enc = GpuPngEncoder::new(&ctx, Config { section: 61440, min_run: 8, filter: Filter::CostAware,
                                               mode: Mode::Auto /* H1 */ })?;
   let png: Vec<u8> = enc.encode(&device_image, Width(w), Height(h), Color::Rgba8).await?;
   enc.encode_to(&device_image, w, h, Color::Rgb8, &mut impl Write).await?;
   ```
   It would own its buffers (typed `DeviceBuffer<u8>`), use its own memory pool and pinned
   staging, validate every precondition, split IDAT, and write the pHYs and sRGB chunks.
3. **Tests and CI:**
   - the corpus harness (`run_pngtest`) as `cargo test` (GPU, ignored by default);
   - `verify_corpus.py` as an external check;
   - CPU-only CI for the core; GPU CI only where a runner exists.

**Cleanup:** remove the poster-specific code (`pack_rgb(a)` dither, `field.rs`, layout), remove
or feature-gate the legacy kernels, and remove the f32-tensor punning.

**Licence:** Rust convention is MIT OR Apache-2.0. The cuda-rust monorepo (cuda-oxide, cutile,
cuda-core, cuda-async) is Apache-2.0, which is compatible.

**Provenance to credit:**
- **Ported code:** `pe_huff_lengths` (Moffat–Katajainen in-place code lengths plus the Kraft
  fix-up) follows **miniz** (MIT). `pe_adler_combine` follows **zlib**'s `adler32_combine`
  (zlib licence). The Deflate tables are from RFC 1951.
- **Ideas only:** libpng's filter heuristic; nvCOMP's entropy-only result; fpng's pixel-distance
  matches; pigz's sync-flushed independent sections; the zlib level-6 matcher constants (legacy
  path).
- **Please check** whether the miniz and zlib ports need their licence text carried along. Our
  reading: the MIT notice yes; zlib needs attribution as an altered version.

---------------------------------------------------------------------------------------------
## 11. How to build and run

**CPU only** (no GPU needed; exercises the shared core and the CPU reference encoders):
```
cd src/cpu_bench && cargo build --release
target/release/pngbench input_rgb8.png outdir [section_bytes]     # env QUICK=1, CFG="chain:min,...", FILTERS=1
```
Every encode is decoded with the `png` crate and must be "pixels identical". The configurations
behave as follows:
- `CFG=0:8` with `61440` is the closest CPU analogue of the GPU default. It uses libpng's filter
  rule; `FILTERS=1` adds the cost-aware rule, which gives the same size as the GPU (21.81 MB on
  Thomas).
- Chain > 0 runs the legacy LZ77 path.

**GPU** (what produced `evidence/`):
1. `scripts/vm_setup.sh` on an Ubuntu 24.04 machine with an NVIDIA driver ≥ R580 installs LLVM 21,
   CUDA 13.3, Rust 1.99.1 with rust-src, rustc-dev and llvm-tools, and clones
   `github.com/NVIDIA/cuda-rust` to `/content/cuda-rust`.
2. Copy `src/math_gpu` to `cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples/math_gpu`, and
   copy `src/pngenc.rs` and `src/pngenc_host.rs` into it.
3. Run from `cuda-rust/cuda-oxide`:
   `MATH_MODE=pngtest POSTER_DIR=/tmp/pngtest cargo oxide run math_gpu`
   - `PNGTEST_QUICK=1` uses small images only; `PNGTEST_COOP=1` uses the default-path
     configurations only; `PNGTEST_KEEP=1` never frees buffers, which helps when triaging with a
     sanitizer.
   - Then: `python3 scripts/verify_corpus.py /tmp/pngtest/manifest.tsv`
4. Poster mode (`MATH_MODE=poster`) needs the font files, which are not in this bundle: Inter and
   JetBrains Mono, OFL, set with `POSTER_FONTS=dir`. The PNG path's switches are:

   | variable | values |
   |---|---|
   | `POSTER_PNG` | gpu, gpu-lz, cpu, crate, all |
   | `POSTER_ALPHA` | 1 |
   | `POSTER_PINNED` | 0 |
   | `POSTER_POOL_KEEP` | 0 |
   | `PAD16_OFF` | 1 |
   | `POSTER_CHUNK` | section bytes |
   | `POSTER_RUN` | minimum run length |
   | `POSTER_FILTER` | cost, sad |

   `scripts/ab.sh`, `alpha2.sh`, `mc.sh` and `rgba.sh` are the exact runs behind `evidence/`.

# Roadmap

Two tracks: fix the screenshot weakness, then turn the research code into a crate. Section
numbers such as "H1" refer to section 7 of [docs/REVIEW_REPORT.md](docs/REVIEW_REPORT.md).

## Track 1: flat content (screenshots, UI, charts)

### The problem

On flat content the default GPU mode is about **1.9× larger than zlib level 6**. The numbers below
come from `evidence/cpu_bench_ui_synthetic.txt` (1920×1080 synthetic UI, 60 KiB sections):

| encoder | size |
|---|---|
| zlib level 6 | 0.08 MB |
| ours, fast path (Huffman + runs ≥ 8, no search) | 0.15 MB |
| ours, legacy LZ77 (hash chains of 8, 32 or 128) | 0.08 MB |

The fast path encodes only literals, runs of one repeated byte (distance 1) and repeated pixels
(distance 3 or 4). Screenshots are full of longer repeats far apart: the same letter shapes,
icons, borders and widget edges. Finding those needs an LZ77 search back through earlier data,
which is what zlib does. On grainy art that search costs more bits than it saves, which is why the
default path dropped it. The legacy LZ77 path gets zlib's size, so the gap is about choosing when
to search, not about the format.

### Options

| option | what it does | gain | cost and risk |
|---|---|---|---|
| **A. Fixed-distance matches** | Besides "same byte" and "same pixel", also try one and two rows up (distance = row stride). No search table; same kernel shape as now. | Catches vertically aligned repeats. Unknown on text, since the Up filter already zeroes many identical rows. | Cheap (maybe +20–40% deflate time), deterministic, little code. Probably won't close the gap alone. |
| **B. Real LZ77 search on the GPU** | A small hash table of earlier positions in shared memory. Warps advance together so the search stays in order, as nvCOMP does. | General; should get close to zlib. | The hardest part to get right (most bug risk), 2–4× slower where used, needs care to stay deterministic, needs fuzzing. |
| **C. Decide per section** | Encode with the fast path first. Only sections that compress very well (say below ~8% of their input) are also encoded with LZ77, and the smaller result is kept. | Only flat sections pay. Poster sections compress to ~21%, so posters keep today's speed and size. | A threshold guess can miss middling content. Needs one extra kernel launch. |
| **D. Hand flat sections to CPU zlib** | Send the flagged sections to the CPU and compress them with zlib. | Best size; trivial to write. | Data goes back and forth, the CPU becomes the bottleneck, and it is no longer all-GPU. |

Other ideas for choosing per section (from H1): a cheap estimate of match potential, such as the
share of 4-byte hashes already seen in the section, or the ratio of the order-0 entropy bound to
the run-only size.

A user-facing setting would also make sense:
- **Fast**: today's mode.
- **Auto** (default): option C.
- **Max**: encode every section both ways and keep the smaller one.

### Plan

1. **Build a mixed test set first.** Screenshots, UI, charts, text, pixel art, photos, renders,
   gradients. Today there is one synthetic UI image and four posters. Check the licence of any
   public image before adding it. Measure size and time against zlib levels 6 and 9.
2. **Prototype on the CPU** in `src/cpu_bench`, reusing the shared core:
   - add option A to `pe_rle_tok`;
   - add option C using the existing `pe_deflate_chunk` LZ77;
   - measure how much of the 1.9× gap A closes, and where C's threshold should sit.

   This needs no GPU and should take about one session.
3. **Ship C on the GPU with the legacy LZ kernel** (`png_deflate`), run only on the flagged
   sections. It is already tested, fast enough on flat data, and images that trigger it are
   usually small. Posters stay at ~36 ms. Before shipping, look at its memcheck reports (section
   5 of the review) or replace it.
4. **Write B only if step 3 is too slow** on very large flat images (for example 8K screenshots),
   as a warp-cooperative LZ77 kernel that replaces the legacy one.

### Tradeoffs

- **Speed vs size:** C keeps photos and renders at today's speed; flat images get slower but much
  smaller.
- **Complexity:** A and C are modest additions to tested code. B is the riskiest code in the
  project.
- **Determinism:** A and C stay deterministic easily. B needs care with parallel table updates.
- **Unknown until step 2:** whether A alone closes much of the gap, and where C's threshold
  should sit.

### Done when

- On the mixed test set, Auto mode is within ~5% of zlib level 6 on flat content.
- Poster sizes and times do not regress (21.81 MB and ~36 ms for Thomas RGB on an L4).
- The corpus test (`MATH_MODE=pngtest`) and `scripts/verify_corpus.py` still pass on every
  configuration, including the new mode.

## Track 2: from research code to a crate

### Must fix before a public release

- **H1. Content sensitivity:** track 1.
- **H2. Safe API.**
  - Stop storing u8/u32 data in f32 tensors; use typed `DeviceBuffer<u8>`.
  - Stop passing raw pointers through `finalize_unchecked`.
  - Check every kernel precondition and return `Result` errors:
    - block size 128 (filter_rows, coop) and 1024 (offsets);
    - `chunk % 4 == 0` and `chunk <= 65471`;
    - `hist` zeroed before mode 5;
    - buffer sizes matching width, height and channels.
- **H3. Size limits.**
  - Kernel totals and offsets are u32, so the stream and the compressed body must stay
    under 4 GiB: check and return an error.
  - Split IDAT (for example every 1 MiB). Today one IDAT is written with an `as u32` length, so
    output over 2 GiB would be silently corrupt.

### Should fix

- **M1. Toolchain and distribution.** It builds only inside the cuda-rust monorepo with pinned
  Rust 1.99.1, LLVM 21, CUDA 13.3 and driver ≥ R580. Options: ship prebuilt PTX with a thin host
  crate, or wait for cuda-oxide releases.
- **M2. Hardware coverage.** Only tested on sm_89 (L4). Test on at least one older and one newer
  architecture.
- **M3. Legacy kernels.** Remove `png_filter` and `png_deflate`, or put them behind a feature
  (unless track 1 step 3 reuses `png_deflate`).
- **M4. Formats and chunks.** Greyscale, palette, 16-bit; the pHYs chunk (the 300 dpi is not
  recorded today), plus sRGB and gAMA. Interlacing is low priority.
- **M5. Download ordering.** Use `copy_to_pinned_host_async` on the launch stream with an
  explicit sync, instead of a synchronous legacy-stream `cuMemcpyDtoH`.
- **M6. Memory pool.** Use the library's own `MemPool` instead of raising the default pool's
  release threshold for the whole process.

### Nice to have

- **L1.** Compute mode 6's cost table once, not once per row.
- **L2.** Make `png_gather` copy words or vectors instead of bytes.
- **L3.** Shorten the serial thread-0 phases (Huffman build, Adler combine, offsets scan).
- **L4.** Set the zlib FLEVEL bits to match the mode.
- **L5.** Write to `impl Write` and return bytes, not only a path.
- **L6.** Reduce the memory footprint (about 3–4× the filtered stream today).
- **L7.** Try caching tokens in shared memory instead of parsing each slice three times.
- Offer "Average filter only" (21.95 MB vs 21.81 MB on Thomas, no selection pass) as a faster
  mode.
- **L8. Batch API for video.** `png_deflate_coop` already compresses k frames per launch (done,
  see evidence/batch_overlay.log); the crate API should take a frame batch too, and batch
  `png_offsets` / `png_gather` (one launch each over k images instead of k launches).

### Crate split (proposal)

1. **`har-png-core`**: `#![no_std]`, no dependencies, from `src/pngenc.rs`. CPU-testable. Add a
   CPU emulation of the GPU section format for differential tests and fuzzing (`cargo-fuzz`).
2. **`har-png-cuda`**: the cuda-oxide kernels plus a typed host API, for example:

   ```rust
   let enc = GpuPngEncoder::new(&ctx, Config {
       section: 61440, min_run: 8, filter: Filter::CostAware, mode: Mode::Auto,
   })?;
   let png: Vec<u8> = enc.encode(&device_image, Width(w), Height(h), Color::Rgba8).await?;
   enc.encode_to(&device_image, w, h, Color::Rgb8, &mut writer).await?;
   ```

   It owns its buffers, memory pool and pinned staging, validates every precondition, splits IDAT
   and writes pHYs and sRGB.
3. **Cleanup:** remove the poster-specific code (`pack_rgb`/`pack_rgba` dither, `field.rs`, the
   layout code).

### Tests and CI

- Done: CPU tests in `src/cpu_bench/tests/core.rs` (the section 8 invariants that can run on the
  CPU, plus encode -> inflate -> decode round trips) and a GitHub Actions workflow that builds,
  tests and runs the bench on every push.
- Turn the GPU corpus harness (`run_pngtest`) into `cargo test`, ignored by default.
- Keep `scripts/verify_corpus.py` as an external check.
- Add a CPU emulation of the GPU section format (`png_deflate_coop`) so its bitstream is tested
  in CI, then fuzz it with `cargo-fuzz`.
- GPU CI only where a runner exists.
- Add the mixed test set from track 1.

### Licence

- Done: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`, `license` in every `Cargo.toml`).
- Done: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the miniz (MIT) and zlib ports, and
  both ported functions are marked in `src/pngenc.rs`. Keep both when the core moves into its own
  crate, and ship the notices file in the published crates.

### Open questions for review

See section 9 of [docs/REVIEW_REPORT.md](docs/REVIEW_REPORT.md): the memory-model soundness of the
coop kernel's bit-offset protocol, the fidelity of the miniz port in degenerate cases, overflow
paths, and whether the legacy kernels' memcheck reports are false positives.

# Contributing

Thanks for looking. har-png is research code on its way to becoming a library;
[ROADMAP.md](ROADMAP.md) lists what is planned and [docs/REVIEW_REPORT.md](docs/REVIEW_REPORT.md)
explains the design.

## Before you open a pull request

Run the CPU checks. They need only a stable Rust toolchain, no GPU:

```bash
cd src/cpu_bench && cargo test --release
```

The tests cover the invariants from section 8 of the review report (token and block bit counts,
Huffman code completeness and length limits, Adler-32 combining, run-token bounds) and encode,
inflate and decode round trips for RGB and RGBA images in every parse configuration. CI runs the
same tests, plus a bench run on `evidence/ui_synthetic.png`.

If you change `src/pngenc.rs` or a kernel, also run the GPU corpus if you can (section 11 of the
review report):

```bash
MATH_MODE=pngtest POSTER_DIR=/tmp/pngtest cargo oxide run math_gpu
```

```bash
python3 scripts/verify_corpus.py /tmp/pngtest/manifest.tsv
```

Say in the pull request whether you ran it and on which GPU. Compression changes should come with
sizes and times before and after (the bench prints both).

## Rules of the road

- `src/pngenc.rs` is shared by the GPU kernels and the CPU code. Keep it `core`-only: no heap,
  no `std`, no floating point in anything that decides the output, so CPU and GPU stay bit-exact.
- Keep formatting changes out of functional pull requests.
- Code adapted from another project needs its licence to be compatible with MIT and Apache-2.0,
  a comment at the function, and an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed under MIT OR
Apache-2.0, without any additional terms or conditions.

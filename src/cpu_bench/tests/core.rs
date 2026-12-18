//! CPU tests for the shared encoder core (`src/pngenc.rs`) and the host framing
//! (`src/pngenc_host.rs`). No GPU needed. Covers the mechanical invariants from section 8 of
//! docs/REVIEW_REPORT.md and full encode -> decode round trips.
#![allow(dead_code, unsafe_op_in_unsafe_fn)]
include!("../../pngenc.rs");
include!("../../pngenc_host.rs");

use std::io::Read;

/// Small deterministic PRNG (xorshift64*), so failures reproduce.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n).map(|_| self.next() as u8).collect() }
}

/// Counts bits instead of writing them.
struct Count(u64);
impl PePut for Count { unsafe fn put(&mut self, _bits: u32, n: u32) { self.0 += n as u64; } }

// ------------------------------------------------------------------ Adler-32

#[test]
fn adler_known_value() {
    // Adler-32 of "Wikipedia" (the example in the Adler-32 article and RFC 1950 checkers)
    assert_eq!(unsafe { pe_adler(b"Wikipedia".as_ptr(), 9) }, 0x11E6_0398);
    assert_eq!(unsafe { pe_adler([].as_ptr(), 0) }, 1);
}

#[test]
fn adler_combine_matches_whole() {
    let mut r = Rng(1);
    for &n in &[0usize, 1, 2, 5551, 5552, 5553, 65520, 65521, 65522, 200_000] {
        let data = r.bytes(n);
        let whole = unsafe { pe_adler(data.as_ptr(), n) };
        for _ in 0..8 {
            let k = if n == 0 { 0 } else { r.below(n as u64 + 1) as usize };
            let a = unsafe { pe_adler(data.as_ptr(), k) };
            let b = unsafe { pe_adler(data.as_ptr().add(k), n - k) };
            assert_eq!(pe_adler_combine(a, b, n - k), whole, "n={n} split={k}");
        }
        // many parts, as the GPU combines per-section values
        let parts: Vec<(u32, usize)> = data.chunks(4099)
            .map(|c| (unsafe { pe_adler(c.as_ptr(), c.len()) }, c.len())).collect();
        assert_eq!(pe_adler_all(&parts), whole);
    }
    // the empty-range combine is the identity
    for a in [1u32, 0x11E6_0398, 0xfff0_fff0] { assert_eq!(pe_adler_combine(a, 1, 0), a); }
}

// ------------------------------------------------------------------ Huffman code lengths

/// Checks one length assignment: used symbols get 1..=maxlen, the code is complete (Kraft sum
/// exactly 1), and a more frequent symbol never gets a longer code.
fn check_lengths(freq: &[u32], maxlen: u32) {
    let n = freq.len();
    let mut lens = vec![0u8; n];
    unsafe { pe_huff_lengths(freq.as_ptr(), n, maxlen, lens.as_mut_ptr()) };
    let mut kraft = 0u64;
    let mut coded = 0;
    for s in 0..n {
        let l = lens[s] as u32;
        if freq[s] > 0 { assert!(l >= 1 && l <= maxlen, "symbol {s} freq {} len {l}", freq[s]); }
        assert!(l <= maxlen);
        if l > 0 { kraft += 1u64 << (maxlen - l); coded += 1; }
    }
    assert!(coded >= 2, "at least two symbols get a code");
    assert_eq!(kraft, 1u64 << maxlen, "code must be complete: freq {freq:?} lens {lens:?}");
    for a in 0..n {
        for b in 0..n {
            if freq[a] > freq[b] && freq[b] > 0 { assert!(lens[a] <= lens[b], "{a} vs {b}"); }
        }
    }
}

#[test]
fn huffman_degenerate_cases() {
    check_lengths(&[0; 30], 15);                           // nothing used: two dummy codes
    let mut one = [0u32; 30]; one[7] = 100; check_lengths(&one, 15);
    let mut two = [0u32; 286]; two[0] = 5; two[285] = 1; check_lengths(&two, 15);
    check_lengths(&[1; 286], 15);                          // all equal
    check_lengths(&[1; 19], 7);                            // code-length code
}

#[test]
fn huffman_length_limit() {
    // Fibonacci frequencies give an unlimited tree deeper than the limit
    let mut fib = vec![1u32, 1];
    while fib.len() < 30 { let k = fib.len(); fib.push(fib[k - 1] + fib[k - 2]); }
    check_lengths(&fib, 15);
    check_lengths(&fib[..19], 7);
    let mut lit = vec![0u32; 286];
    for (i, f) in fib.iter().enumerate() { lit[i * 9] = *f; }
    check_lengths(&lit, 15);
}

#[test]
fn huffman_random() {
    let mut r = Rng(2);
    for _ in 0..500 {
        let (n, maxlen) = match r.below(3) { 0 => (286, 15), 1 => (30, 15), _ => (19, 7) };
        let used = r.below(n as u64) as usize + 1;
        let mut f = vec![0u32; n];
        for _ in 0..used {
            let s = r.below(n as u64) as usize;
            f[s] = 1 + (r.next() >> (r.below(60) + 4)) as u32 % 1_000_000;
        }
        check_lengths(&f, maxlen);
    }
}

// ------------------------------------------------------------------ token and block bits

/// A token stream that uses every literal, every length 3..258 and distances 1..4
/// (everything `pe_rle_tok` can produce), plus some longer distances.
fn all_tokens() -> Vec<u32> {
    let mut t: Vec<u32> = (0..256).collect();
    for len in 3u32..=258 {
        for dist in [1u32, 2, 3, 4, 5, 100, 4097, 32768] { t.push(0x8000_0000 | (len << 16) | dist); }
    }
    t
}

fn histogram(toks: &[u32]) -> ([u32; 286], [u32; 30]) {
    let (mut fl, mut fd) = ([0u32; 286], [0u32; 30]);
    for &tk in toks {
        if tk & 0x8000_0000 == 0 { fl[tk as usize] += 1; }
        else { fl[257 + pe_len_code((tk >> 16) & 0x1ff)] += 1; fd[pe_dist_code(tk & 0xffff)] += 1; }
    }
    (fl, fd)
}

#[test]
fn tok_bits_equals_written_bits() {
    let toks = all_tokens();
    let (mut fl, fd) = histogram(&toks);
    let mut b = PeBlock::new();
    unsafe { pe_block_plan(fl.as_mut_ptr(), fd.as_ptr(), &mut b) };
    for &tk in &toks {
        let mut c = Count(0);
        unsafe { pe_put_tok(&mut c, tk, b.lut_l.as_ptr(), b.lut_d.as_ptr()) };
        let est = unsafe { pe_tok_bits(tk, b.lut_l.as_ptr(), b.lut_d.as_ptr()) };
        assert_eq!(c.0, est as u64, "token {tk:#x}");
    }
}

#[test]
fn block_plan_equals_written_bits() {
    let mut r = Rng(3);
    let base = all_tokens();
    for round in 0..50 {
        // random multiset of tokens, sometimes literal-only (dummy distance codes)
        let n = 1 + r.below(5000) as usize;
        let lit_only = round % 5 == 0;
        let toks: Vec<u32> = (0..n).map(|_| {
            if lit_only { let k = 1 + r.below(256); (r.below(k) as u32) & 0xff } else { base[r.below(base.len() as u64) as usize] }
        }).collect();
        let (mut fl, fd) = histogram(&toks);
        let mut b = PeBlock::new();
        let (hdr, data) = unsafe { pe_block_plan(fl.as_mut_ptr(), fd.as_ptr(), &mut b) };
        let mut c = Count(0);
        unsafe {
            pe_block_header(&b, &mut c);
            assert_eq!(c.0, hdr, "header bits");
            for &tk in &toks { pe_put_tok(&mut c, tk, b.lut_l.as_ptr(), b.lut_d.as_ptr()); }
        }
        c.0 += b.ll[256] as u64; // end of block
        assert_eq!(c.0, hdr + data, "round {round}");
    }
}

#[test]
fn rle_tokens_stay_in_bounds() {
    let mut r = Rng(4);
    for _ in 0..200 {
        let n = 1 + r.below(3000) as usize;
        // long runs and repeated pixels, with some noise
        let mut src = Vec::with_capacity(n + 8);
        src.extend_from_slice(&[9, 9, 9, 9, 9, 9, 9, 9]); // readable bytes before the section
        while src.len() < n + 8 {
            match r.below(3) {
                0 => { let v = r.next() as u8; for _ in 0..r.below(400) { src.push(v); } }
                1 => { let p = r.bytes(4); let k = 3 + r.below(2) as usize; for _ in 0..r.below(200) { src.extend_from_slice(&p[..k]); } }
                _ => { let k = r.below(20) as usize; src.extend(r.bytes(k)) }
            }
        }
        src.truncate(n + 8);
        for pix in [0usize, 3, 4] {
            for back in [false, true] {
                let s = unsafe { src.as_ptr().add(8) };
                let mut i = 0;
                while i < n {
                    let (tk, adv) = unsafe { pe_rle_tok(s, i, n, 8, back, pix) };
                    assert!(adv >= 1 && i + adv <= n);
                    if tk & 0x8000_0000 != 0 {
                        let (len, dist) = (((tk >> 16) & 0x1ff) as usize, (tk & 0xffff) as usize);
                        assert_eq!(len, adv);
                        assert!((3..=258).contains(&len) && (1..=4).contains(&dist));
                        assert!(back || i >= dist, "reads before the section without back");
                        for k in 0..len { assert_eq!(src[8 + i + k], src[8 + i + k - dist]); }
                    }
                    i += adv;
                }
            }
        }
    }
}

// ------------------------------------------------------------------ full round trips

fn test_image(pat: u32, w: usize, h: usize, bpp: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    let mut img = vec![0u8; w * h * bpp];
    for y in 0..h {
        for x in 0..w {
            for c in 0..bpp {
                let v = match pat {
                    0 => r.next() as u8,                                          // noise
                    1 => ((x / 16 + y / 9) % 3 * 90) as u8,                       // flat panels
                    2 => (x * 255 / w.max(1)) as u8 ^ (c as u8 * 40),             // gradient
                    3 => if (x / 3 + y) % 7 == 0 { 20 } else { 230 },             // text-like stripes
                    _ => ((x * y) as u8).wrapping_add(r.below(3) as u8),          // grain on structure
                };
                img[(y * w + x) * bpp + c] = if bpp == 4 && c == 3 && pat == 1 { if x % 5 == 0 { 0 } else { 255 } } else { v };
            }
        }
    }
    img
}

/// zlib stream exactly as `pe_write_png` frames it.
fn zlib_stream(segs: &[Vec<u8>], adler: u32) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    for s in segs { z.extend_from_slice(s); }
    z.extend_from_slice(&[0x03, 0x00]);
    z.extend_from_slice(&adler.to_be_bytes());
    z
}

fn decode_png(path: &std::path::Path) -> (Vec<u8>, u32, u32, png::ColorType) {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    let mut rd = dec.read_info().unwrap();
    let mut buf = vec![0u8; rd.output_buffer_size().unwrap()];
    let info = rd.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (buf, info.width, info.height, info.color_type)
}

#[test]
fn round_trip_all_configs() {
    let dir = std::env::temp_dir().join(format!("har-png-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // (max_chain, min_match): runs >= 8 (the GPU default's parse), Huffman only, LZ77 levels
    let cfgs = [(0u32, 8usize), (0, 0), (0, 3), (8, 3), (128, 6)];
    let sizes = [(1usize, 1usize), (2, 3), (257, 259), (1000, 70), (64, 1024)];
    let mut n = 0;
    for bpp in [3usize, 4] {
        for (si, &(w, h)) in sizes.iter().enumerate() {
            for pat in 0..5u32 {
                let img = test_image(pat, w, h, bpp, 100 + si as u64 * 7 + pat as u64);
                let raw = pe_filter_image_cost(&img, w, h, bpp);
                assert_eq!(raw.len(), h * (bpp * w + 1));
                for &(chain, mm) in &cfgs {
                    for chunk in [8192usize, 61440] {
                        let (segs, adler) = pe_deflate_cpu(&raw, chunk, chain, 0, mm, bpp);
                        // 1. the zlib stream inflates to the filtered bytes, Adler-32 checked
                        let mut out = Vec::new();
                        flate2::read::ZlibDecoder::new(&zlib_stream(&segs, adler)[..])
                            .read_to_end(&mut out).unwrap();
                        assert!(out == raw, "inflate mismatch bpp={bpp} {w}x{h} pat={pat} cfg={chain}:{mm} chunk={chunk}");
                        // 2. the PNG file decodes to the original pixels (CRCs checked)
                        let p = dir.join("t.png");
                        let size = pe_write_png(p.to_str().unwrap(), w, h, bpp, &segs, adler).unwrap();
                        assert_eq!(size as u64, std::fs::metadata(&p).unwrap().len());
                        let (px, pw, ph, ct) = decode_png(&p);
                        assert_eq!((pw as usize, ph as usize), (w, h));
                        assert_eq!(ct, if bpp == 4 { png::ColorType::Rgba } else { png::ColorType::Rgb });
                        assert!(px == img, "pixel mismatch bpp={bpp} {w}x{h} pat={pat} cfg={chain}:{mm} chunk={chunk}");
                        n += 1;
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(n, 2 * 5 * 5 * 5 * 2);
}

#[test]
fn every_filter_mode_round_trips() {
    let (w, h) = (97, 31);
    for bpp in [3usize, 4] {
        let img = test_image(4, w, h, bpp, 9);
        let cost = pe_cost_table(&pe_filter_image(&img, w, h, bpp), bpp * w);
        for mode in 0..=6u32 {
            let raw = pe_filter_image_mode(&img, w, h, bpp, mode, &cost);
            let (segs, adler) = pe_deflate_cpu(&raw, 61440, 0, 0, 8, bpp);
            let mut out = Vec::new();
            flate2::read::ZlibDecoder::new(&zlib_stream(&segs, adler)[..]).read_to_end(&mut out).unwrap();
            assert!(out == raw);
            // unfilter with the png crate by writing and decoding the file
            let p = std::env::temp_dir().join(format!("har-png-mode-{}-{bpp}-{mode}.png", std::process::id()));
            pe_write_png(p.to_str().unwrap(), w, h, bpp, &segs, adler).unwrap();
            let (px, _, _, _) = decode_png(&p);
            std::fs::remove_file(&p).ok();
            assert!(px == img, "mode {mode} bpp {bpp}");
        }
    }
}

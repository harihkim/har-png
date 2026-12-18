//! cuda-oxide SIMT stage of the attractor film: one GPU thread per particle.
//! The math is `field.rs`, the same file the CPU preview and the audio generator use.
//!
//! Per frame (one stream, in order):
//!   setup  1 thread       Params for this frame (field blend weights, camera, palette)
//!   fade   1 thr/float    glow buffer *= DECAY  (light trails)
//!   step   1 thr/particle SUBSTEPS x RK2 through the blended field, respawn escapees,
//!                         project + additive splat with f32 atomics into the glow buffer
//! Once: `init` (particles in a ball), `backdrop` (static gradient image).
#![allow(dead_code, non_snake_case, unsafe_op_in_unsafe_fn)]
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::{kernel, thread, SharedArray};
use cuda_host::cuda_module;

include!("../../field.rs");
include!("../../pngenc.rs");


/// Bit writer for many threads sharing one output: ORs whole 32-bit words into a zeroed
/// buffer, so the words two threads share at their boundaries come out right.
struct PeBitsOr { out: *mut u32, w: usize, acc: u64, n: u32 }
impl PeBitsOr {
    unsafe fn at(out: *mut u32, bit: u64) -> Self {
        PeBitsOr { out, w: (bit >> 5) as usize, acc: 0, n: (bit & 31) as u32 }
    }
    #[inline(always)]
    unsafe fn or(&self, w: usize, v: u32) {
        if v != 0 { (&*(self.out.add(w) as *const DeviceAtomicU32)).fetch_or(v, AtomicOrdering::Relaxed); }
    }
    unsafe fn flush(&mut self) { if self.n > 0 { self.or(self.w, self.acc as u32); } }
}
impl PePut for PeBitsOr {
    #[inline(always)]
    unsafe fn put(&mut self, bits: u32, n: u32) {
        self.acc |= (bits as u64) << self.n;
        self.n += n;
        if self.n >= 32 {
            self.or(self.w, self.acc as u32);
            self.w += 1; self.acc >>= 32; self.n -= 32;
        }
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub unsafe fn setup(fi: u32, prm: *mut Params) {
        if thread::index_1d().get() == 0 {
            unsafe { core::ptr::write(prm, params(fi as usize)) };
        }
    }

    /// Positions are AoS xyz floats.
    #[kernel]
    pub unsafe fn init(n: u32, pos: *mut f32) {
        let i = thread::index_1d().get();
        if i < n as usize {
            let p = spawn(i as u32, 0);
            unsafe { *pos.add(3 * i) = p.0; *pos.add(3 * i + 1) = p.1; *pos.add(3 * i + 2) = p.2; }
        }
    }

    /// Static background, planar [4, w*h] (row 3 stays 0: cutile tiles need power-of-two rows).
    #[kernel]
    pub unsafe fn backdrop(w: u32, h: u32, bg: *mut f32) {
        let i = thread::index_1d().get();
        let (w, h) = (w as usize, h as usize);
        let n = w * h;
        if i < n {
            let c = background(i % w, i / w, w, h);
            unsafe { *bg.add(i) = c.0; *bg.add(n + i) = c.1; *bg.add(2 * n + i) = c.2; }
        }
    }

    #[kernel]
    pub unsafe fn fade(len: u32, acc: *mut f32) {
        let i = thread::index_1d().get();
        if i < len as usize { unsafe { *acc.add(i) *= DECAY } }
    }

    #[kernel]
    pub unsafe fn step(fi: u32, n: u32, w: u32, h: u32, wsplat: f32,
                       prm: *const Params, pos: *mut f32, acc: *mut f32) {
        let i = thread::index_1d().get();
        if i < n as usize {
            let pr = unsafe { &*prm };
            let (w, h) = (w as usize, h as usize);
            let npx = w * h;
            let mut p = unsafe { v(*pos.add(3 * i), *pos.add(3 * i + 1), *pos.add(3 * i + 2)) };
            for s in 0..SUBSTEPS {
                let (q, speed) = advance(p, pr);
                p = if escaped(q) { spawn(i as u32, fi * SUBSTEPS as u32 + s as u32 + 1) } else { q };
                if let Some((x, y, b)) = project(p, &pr.cam, w, h) {
                    let c = splat_color(pr, speed, i as u32) * (b * wsplat);
                    let k = y * w + x;
                    unsafe {
                        (&*(acc.add(k) as *const DeviceAtomicF32)).fetch_add(c.0, AtomicOrdering::Relaxed);
                        (&*(acc.add(npx + k) as *const DeviceAtomicF32)).fetch_add(c.1, AtomicOrdering::Relaxed);
                        (&*(acc.add(2 * npx + k) as *const DeviceAtomicF32)).fetch_add(c.2, AtomicOrdering::Relaxed);
                    }
                }
            }
            unsafe { *pos.add(3 * i) = p.0; *pos.add(3 * i + 1) = p.1; *pos.add(3 * i + 2) = p.2; }
        }
    }

    // ================================================================ posters
    // Canvas buffers are planar [4, stride] with stride >= w*h a multiple of 1024
    // (cutile tiles need power-of-two shapes that divide the length).

    #[kernel]
    pub unsafe fn setup_still(attr: u32, a: f32, e: f32, r: f32, focal: f32, spread: f32, tscale: f32, prm: *mut Params) {
        if thread::index_1d().get() == 0 {
            unsafe { core::ptr::write(prm, params_still(attr as usize, a, e, r, focal, spread, tscale)) };
        }
    }

    #[kernel]
    pub unsafe fn poster_backdrop(w: u32, h: u32, stride: u32, cx: f32, cy: f32,
                                  ar: f32, ag: f32, ab: f32, bg: *mut f32) {
        let i = thread::index_1d().get();
        let (w, h, st) = (w as usize, h as usize, stride as usize);
        if i < w * h {
            let c = poster_bg(i % w, i / w, w, h, cx, cy, v(ar, ag, ab));
            unsafe { *bg.add(i) = c.0; *bg.add(st + i) = c.1; *bg.add(2 * st + i) = c.2; }
        }
    }

    /// Particles through one attractor; splat into the art panel (px0, py0, pw, ph) of the
    /// canvas when wsplat > 0 (burn-in passes use wsplat = 0).
    #[kernel]
    pub unsafe fn step_panel(iter: u32, n: u32, cw: u32, ch: u32, stride: u32,
                             px0: f32, py0: f32, pw: u32, ph: u32, wsplat: f32,
                             prm: *const Params, pos: *mut f32, acc: *mut f32) {
        let i = thread::index_1d().get();
        if i < n as usize {
            let pr = unsafe { &*prm };
            let (cw, ch, st) = (cw as usize, ch as usize, stride as usize);
            let mut p = unsafe { v(*pos.add(3 * i), *pos.add(3 * i + 1), *pos.add(3 * i + 2)) };
            for s in 0..SUBSTEPS {
                let (q, speed) = advance(p, pr);
                p = if escaped(q) { spawn(i as u32, iter * SUBSTEPS as u32 + s as u32 + 1) } else { q };
                if wsplat > 0.0 {
                    if let Some((x, y, b)) = project(p, &pr.cam, pw as usize, ph as usize) {
                        let (cx, cy) = (x as f32 + px0, y as f32 + py0);
                        if cx >= 0.0 && cy >= 0.0 && cx < cw as f32 && cy < ch as f32 {
                            let k = cy as usize * cw + cx as usize;
                            let c = splat_color(pr, speed, i as u32) * (b * wsplat);
                            unsafe {
                                (&*(acc.add(k) as *const DeviceAtomicF32)).fetch_add(c.0, AtomicOrdering::Relaxed);
                                (&*(acc.add(st + k) as *const DeviceAtomicF32)).fetch_add(c.1, AtomicOrdering::Relaxed);
                                (&*(acc.add(2 * st + k) as *const DeviceAtomicF32)).fetch_add(c.2, AtomicOrdering::Relaxed);
                            }
                        }
                    }
                }
            }
            unsafe { *pos.add(3 * i) = p.0; *pos.add(3 * i + 1) = p.1; *pos.add(3 * i + 2) = p.2; }
        }
    }

    /// Rasterise one glyph / rule outline: one thread per pixel of its bounding box.
    /// Accumulates premultiplied colour (rows 0-2) and alpha (row 3) into `txt`.
    #[kernel]
    pub unsafe fn glyph(cw: u32, ch: u32, stride: u32, txt: *mut f32, segs: *const f32, seg0: u32, nseg: u32,
                        ox: f32, oy: f32, ppu: f32, bx0: i32, by0: i32, bw: u32, bh: u32,
                        r: f32, g: f32, b: f32, a: f32) {
        let t = thread::index_1d().get();
        if t < (bw * bh) as usize {
            let x = bx0 + (t % bw as usize) as i32;
            let y = by0 + (t / bw as usize) as i32;
            if x >= 0 && y >= 0 && x < cw as i32 && y < ch as i32 {
                let fx = (x as f32 + 0.5 - ox) / ppu;
                let fy = (oy - (y as f32 + 0.5)) / ppu;
                let cov = unsafe { outline_coverage(segs.add(4 * seg0 as usize), nseg as usize, fx, fy, ppu) } * a;
                if cov > 0.0 {
                    let (k, st) = (y as usize * cw as usize + x as usize, stride as usize);
                    unsafe {
                        (&*(txt.add(k) as *const DeviceAtomicF32)).fetch_add(r * cov, AtomicOrdering::Relaxed);
                        (&*(txt.add(st + k) as *const DeviceAtomicF32)).fetch_add(g * cov, AtomicOrdering::Relaxed);
                        (&*(txt.add(2 * st + k) as *const DeviceAtomicF32)).fetch_add(b * cov, AtomicOrdering::Relaxed);
                        (&*(txt.add(3 * st + k) as *const DeviceAtomicF32)).fetch_add(cov, AtomicOrdering::Relaxed);
                    }
                }
            }
        }
    }

    /// Text over art: out = img * (1 - alpha) + text (premultiplied). In place on `img`.
    #[kernel]
    pub unsafe fn compose(n: u32, stride: u32, img: *mut f32, txt: *const f32) {
        let i = thread::index_1d().get();
        if i < n as usize {
            let st = stride as usize;
            unsafe {
                let al = (*txt.add(3 * st + i)).min(1.0);
                for c in 0..3 { *img.add(c * st + i) = *img.add(c * st + i) * (1.0 - al) + *txt.add(c * st + i); }
            }
        }
    }
    // ------------------------------------------------------------ PNG encoder (pngenc.rs)
    /// Dither + quantise planar f32 RGB to interleaved RGB8 (same dither as the CPU path).
    #[kernel]
    pub unsafe fn pack_rgb(n: u32, stride: u32, img: *const f32, rgb: *mut u8) {
        let k = thread::index_1d().get();
        if k < n as usize {
            for c in 0..3usize {
                let d = (rnd(k as u32, c as u32 + 99) - 0.5) / 255.0;
                let v = clampf(*img.add(c * stride as usize + k) + d, 0.0, 1.0) * 255.0 + 0.5;
                *rgb.add(k * 3 + c) = v as u8;
            }
        }
    }

    /// Transparent poster: `img` is the art graded over a black backdrop, i.e. emitted light.
    /// Light becomes alpha = max channel, colour = light / alpha (exact over black, a glow layer
    /// elsewhere); the text (premultiplied colour, row 3 = coverage) goes over it. Writes dithered
    /// straight (non-premultiplied) RGBA8; fully transparent pixels get colour 0.
    #[kernel]
    pub unsafe fn pack_rgba(n: u32, stride: u32, img: *const f32, txt: *const f32, rgba: *mut u8) {
        let k = thread::index_1d().get();
        if k < n as usize {
            let st = stride as usize;
            let c = [clampf(*img.add(k), 0.0, 1.0), clampf(*img.add(st + k), 0.0, 1.0), clampf(*img.add(2 * st + k), 0.0, 1.0)];
            let ta = clampf(*txt.add(3 * st + k), 0.0, 1.0);
            let a = c[0].max(c[1]).max(c[2]) * (1.0 - ta) + ta;
            let da = (rnd(k as u32, 102) - 0.5) / 255.0;
            let a8 = (clampf(a + da, 0.0, 1.0) * 255.0 + 0.5) as u8;
            *rgba.add(k * 4 + 3) = a8;
            for ch in 0..3usize {
                let pm = c[ch] * (1.0 - ta) + *txt.add(ch * st + k);
                let col = if a > 1e-6 { pm / a } else { 0.0 };
                let d = (rnd(k as u32, ch as u32 + 99) - 0.5) / 255.0;
                *rgba.add(k * 4 + ch) = if a8 == 0 { 0 } else { (clampf(col + d, 0.0, 1.0) * 255.0 + 0.5) as u8 };
            }
        }
    }

    /// PNG row filters: one thread per row (picks the best of the five filters).
    #[kernel]
    pub unsafe fn png_filter(w: u32, h: u32, bpp: u32, rgb: *const u8, raw: *mut u8) {
        let y = thread::index_1d().get();
        if y < h as usize {
            let rl = bpp as usize * w as usize;
            let prev = if y == 0 { core::ptr::null() } else { rgb.add((y - 1) * rl) };
            pe_filter_row(rgb.add(y * rl), prev, rl, bpp as usize, raw.add(y * (rl + 1)));
        }
    }

    /// PNG row filters, one block of PE_COOP threads per row: threads score all five filters on
    /// interleaved bytes (coalesced), sums meet in shared memory, then every thread writes its bytes
    /// with the winner. mode 5: libpng's min sum |signed residual| (same tie rule as
    /// `pe_filter_row`), and the residuals are histogrammed into `hist` (256 u32, zeroed);
    /// mode 6: min estimated code length, costs from `hist` (`pe_cost_from_hist`), so a mode-5
    /// launch followed by a mode-6 launch is `pe_filter_image_cost`.
    #[kernel]
    pub unsafe fn png_filter_rows(w: u32, h: u32, bpp: u32, rgb: *const u8, raw: *mut u8, hist: *mut u32, mode: u32) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut COST: SharedArray<u16, 256> = SharedArray::UNINIT;
        static mut HIST: SharedArray<u32, 256> = SharedArray::UNINIT;
        let sums = SharedArray::as_raw_mut_ptr(&raw mut SUMS);
        let cost = SharedArray::as_raw_mut_ptr(&raw mut COST);
        let lh = SharedArray::as_raw_mut_ptr(&raw mut HIST);
        let y = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        if y >= h as usize { return; }
        let bp = bpp as usize;
        let rl = bp * w as usize;
        let cur = rgb.add(y * rl);
        let prev = if y == 0 { core::ptr::null() } else { rgb.add((y - 1) * rl) };
        let out = raw.add(y * (rl + 1));
        if t < 8 { *sums.add(t) = 0; }
        if mode == 6 { if t == 0 { pe_cost_from_hist(hist, cost); } }
        else { let mut v = t; while v < 256 { *lh.add(v) = 0; v += PE_COOP; } }
        thread::sync_threads();
        let mut s = [0u32; 5];
        let mut i = t;
        while i < rl {
            let x = *cur.add(i) as i32;
            let a = if i >= bp { *cur.add(i - bp) as i32 } else { 0 };
            let b = if y > 0 { *prev.add(i) as i32 } else { 0 };
            let c = if y > 0 && i >= bp { *prev.add(i - bp) as i32 } else { 0 };
            for f in 0..5u32 {
                let r = (pe_filt(f, x, a, b, c) & 0xff) as usize;
                s[f as usize] += if mode == 6 { *cost.add(r) as u32 } else { (r as u8 as i8 as i32).unsigned_abs() };
            }
            i += PE_COOP;
        }
        for f in 0..5 { if s[f] > 0 { (&*(sums.add(f) as *const BlockAtomicU32)).fetch_add(s[f], AtomicOrdering::Relaxed); } }
        thread::sync_threads();
        let mut best = 0u32;
        for f in 1..5u32 { if *sums.add(f as usize) < *sums.add(best as usize) { best = f; } }
        if t == 0 { *out = best as u8; }
        let mut i = t;
        while i < rl {
            let x = *cur.add(i) as i32;
            let a = if i >= bp { *cur.add(i - bp) as i32 } else { 0 };
            let b = if y > 0 { *prev.add(i) as i32 } else { 0 };
            let c = if y > 0 && i >= bp { *prev.add(i - bp) as i32 } else { 0 };
            let r = (pe_filt(best, x, a, b, c) & 0xff) as u8;
            *out.add(1 + i) = r;
            if mode != 6 { (&*(lh.add(r as usize) as *const BlockAtomicU32)).fetch_add(1, AtomicOrdering::Relaxed); }
            i += PE_COOP;
        }
        if mode != 6 {
            thread::sync_threads();
            let mut v = t;
            while v < 256 {
                let c = *lh.add(v);
                if c > 0 { (&*(hist.add(v) as *const DeviceAtomicU32)).fetch_add(c, AtomicOrdering::Relaxed); }
                v += PE_COOP;
            }
        }
    }

    /// One thread per chunk of the filtered stream: LZ77 + dynamic Huffman into its slot.
    /// `prime` bytes before the chunk are used as dictionary. meta[2c] = compressed bytes,
    /// meta[2c+1] = Adler-32 of the chunk's input.
    #[kernel]
    pub unsafe fn png_deflate(nch: u32, total: u32, chunk: u32, max_chain: u32, prime: u32, hb: u32, min_match: u32,
                              raw: *const u8, scratch: *mut u32, out: *mut u8, meta: *mut u32) {
        let c = thread::index_1d().get();
        if c < nch as usize {
            let (ch, pr) = (chunk as usize, prime as usize);
            let start = c * ch;
            let len = if total as usize - start < ch { total as usize - start } else { ch };
            let pre = if start < pr { start } else { pr };
            let hsize = 1usize << hb;
            let base = scratch.add(c * (hsize + (pr + ch + 1) / 2 + ch));
            let size = pe_deflate_chunk(raw.add(start), len, pre, base, base.add(hsize) as *mut u16,
                                        base.add(hsize + (pr + ch + 1) / 2), out.add(c * (ch + PE_SLACK)),
                                        max_chain, hb, min_match as usize, 3);
            *meta.add(2 * c) = size as u32;
            *meta.add(2 * c + 1) = pe_adler(raw.add(start), len);
        }
    }

    /// Block-cooperative deflate, PE_COOP threads per chunk (`pix` = bytes per pixel for the
    /// repeated-pixel runs, 0 = off), no hash tables (nvCOMP's
    /// "entropy only" finding: on filtered image residuals LZ77 matches cost more than they save).
    ///   1. each thread parses its slice of the chunk (literals; with min_run >= 3 also byte runs
    ///      as distance-1 matches, zlib's Z_RLE) into a shared-memory histogram
    ///   2. thread 0 builds the Huffman codes (zlib's tree + header code, pngenc.rs)
    ///   3. each thread counts its bits; an exclusive scan gives every thread its bit offset
    ///   4. all threads write their bits at once (atomic OR on the shared boundary words)
    /// Falls back to a stored block if that is smaller. Output/meta as `png_deflate`.
    /// Batches: launch a grid of k * ceil(total / chunk) blocks over k filtered images stored
    /// back to back (`total` bytes each) to compress them in one launch; slot and meta index are
    /// the block index, so image j's sections are blocks j*nch .. (j+1)*nch. The bytes are
    /// identical to k separate launches (a grid of exactly nch blocks is the single-image case).
    #[kernel]
    pub unsafe fn png_deflate_coop(total: u32, chunk: u32, min_run: u32, pix: u32, raw: *const u8,
                                   out: *mut u8, meta: *mut u32) {
        static mut HL: SharedArray<u32, 286> = SharedArray::UNINIT;
        static mut HD: SharedArray<u32, 30> = SharedArray::UNINIT;
        static mut LL: SharedArray<u32, 286> = SharedArray::UNINIT;
        static mut LD: SharedArray<u32, 30> = SharedArray::UNINIT;
        static mut OFF: SharedArray<u32, 128> = SharedArray::UNINIT;
        static mut ADL: SharedArray<u32, 128> = SharedArray::UNINIT;
        static mut MISC: SharedArray<u32, 4> = SharedArray::UNINIT;
        let hl = SharedArray::as_raw_mut_ptr(&raw mut HL);
        let hd = SharedArray::as_raw_mut_ptr(&raw mut HD);
        let lutl = SharedArray::as_raw_mut_ptr(&raw mut LL);
        let lutd = SharedArray::as_raw_mut_ptr(&raw mut LD);
        let off = SharedArray::as_raw_mut_ptr(&raw mut OFF);
        let adl = SharedArray::as_raw_mut_ptr(&raw mut ADL);
        let misc = SharedArray::as_raw_mut_ptr(&raw mut MISC);

        let c = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let ch = chunk as usize;
        // batches: a grid of k * ceil(total / chunk) blocks compresses k images whose filtered
        // streams (`total` bytes each) lie back to back in `raw`; chunks never span two images
        let nper = (total as usize + ch - 1) / ch;
        let img = c / nper;
        let start = (c % nper) * ch;
        let len = if total as usize - start < ch { total as usize - start } else { ch };
        let src = raw.add(img * total as usize + start);
        let dst = out.add(c * (ch + PE_SLACK));
        let seg = (len + PE_COOP - 1) / PE_COOP;
        let a = if t * seg < len { t * seg } else { len };
        let b = if a + seg < len { a + seg } else { len };
        let mr = min_run as usize;
        let back = start > 0;
        let px = pix as usize;

        // ---- 1. zero histogram + output slot, then histogram the parse
        let mut s = t;
        while s < 286 { *hl.add(s) = 0; if s < 30 { *hd.add(s) = 0; } s += PE_COOP; }
        let dw = dst as *mut u32;
        let mut k = t;
        while k < (len + PE_SLACK) / 4 { *dw.add(k) = 0; k += PE_COOP; }
        thread::sync_threads();
        let (mut cur, mut cnt) = (u32::MAX, 0u32); // merge repeats: fewer conflicting atomics
        let mut nd = [0u32; 4]; // runs at distance 1..=4 (byte runs, repeated RGB/RGBA pixels)
        let mut i = a;
        while i < b {
            let (tk, adv) = pe_rle_tok(src, i, b, mr, back, px);
            let sym = if tk & 0x8000_0000 == 0 { tk } else {
                nd[((tk & 0xffff) - 1) as usize & 3] += 1;
                257 + pe_len_code((tk >> 16) & 0x1ff) as u32
            };
            if sym == cur { cnt += 1; } else {
                if cnt > 0 { (&*(hl.add(cur as usize) as *const BlockAtomicU32)).fetch_add(cnt, AtomicOrdering::Relaxed); }
                cur = sym; cnt = 1;
            }
            i += adv;
        }
        if cnt > 0 { (&*(hl.add(cur as usize) as *const BlockAtomicU32)).fetch_add(cnt, AtomicOrdering::Relaxed); }
        for d in 0..4 { // distance d+1 has distance code d
            if nd[d] > 0 { (&*(hd.add(d) as *const BlockAtomicU32)).fetch_add(nd[d], AtomicOrdering::Relaxed); }
        }
        *adl.add(t) = pe_adler(src.add(a), b - a);
        thread::sync_threads();

        // ---- 2. thread 0: Huffman codes; the histogram gives the exact size, so it also picks
        //         stored vs dynamic, writes header + trailer, and combines the Adler-32s
        if t == 0 {
            let mut blk = PeBlock::new();
            let mut fl = [0u32; 286];
            let mut fd = [0u32; 30];
            for s in 0..286 { fl[s] = *hl.add(s); }
            for s in 0..30 { fd[s] = *hd.add(s); }
            let (hdr, data) = pe_block_plan(fl.as_mut_ptr(), fd.as_ptr(), &mut blk);
            let end = hdr + data + 3;                       // + empty stored block header
            let e = ((end + 7) / 8) as usize;               // its aligned LEN/NLEN start here
            let stored = e + 4 >= len + 5;
            if !stored {
                for s in 0..286 { *lutl.add(s) = blk.lut_l[s]; }
                for s in 0..30 { *lutd.add(s) = blk.lut_d[s]; }
                let mut w = PeBitsOr::at(dw, 0);
                pe_block_header(&blk, &mut w);
                w.flush();
                let mut w = PeBitsOr::at(dw, hdr + data - blk.ll[256] as u64);
                w.put(blk.cl[256] as u32, blk.ll[256] as u32);
                w.flush();
                let (p2, p3) = (e + 2, e + 3);              // LEN = 0000, NLEN = FFFF
                w.or(p2 / 4, 0xff << (8 * (p2 % 4)));
                w.or(p3 / 4, 0xff << (8 * (p3 % 4)));
            }
            let mut adler = 1u32;
            for j in 0..PE_COOP {
                let aj = if j * seg < len { j * seg } else { len };
                let bj = if aj + seg < len { aj + seg } else { len };
                adler = pe_adler_combine(adler, *adl.add(j), bj - aj);
            }
            *misc.add(0) = stored as u32;
            *misc.add(1) = hdr as u32;
            *meta.add(2 * c) = if stored { len + 5 } else { e + 4 } as u32;
            *meta.add(2 * c + 1) = adler;
        }
        thread::sync_threads();

        if *misc.add(0) != 0 {
            // stored block: BFINAL=0 BTYPE=00, aligned LEN/NLEN, raw bytes
            if t == 0 {
                *dst = 0;
                *dst.add(1) = len as u8; *dst.add(2) = (len >> 8) as u8;
                *dst.add(3) = !(len as u8); *dst.add(4) = !((len >> 8) as u8);
            }
            for j in a..b { *dst.add(5 + j) = *src.add(j); }
            return;
        }

        // ---- 3. bits per thread, exclusive scan
        let mut bits = 0u32;
        let mut i = a;
        while i < b {
            let (tk, adv) = pe_rle_tok(src, i, b, mr, back, px);
            bits += pe_tok_bits(tk, lutl, lutd);
            i += adv;
        }
        *off.add(t) = bits;
        thread::sync_threads();
        if t == 0 {
            let mut acc = *misc.add(1);
            for j in 0..PE_COOP { let v = *off.add(j); *off.add(j) = acc; acc += v; }
        }
        thread::sync_threads();

        // ---- 4. every thread writes its tokens at its offset
        let mut w = PeBitsOr::at(dw, *off.add(t) as u64);
        let mut i = a;
        while i < b {
            let (tk, adv) = pe_rle_tok(src, i, b, mr, back, px);
            pe_put_tok(&mut w, tk, lutl, lutd);
            i += adv;
        }
        w.flush();
    }

    /// Chunk metadata -> stream layout, on the GPU (one block of 1024 threads): exclusive scan of
    /// the compressed sizes into `offs`, Adler-32 of the whole filtered stream combined in order,
    /// and a bounds check of every size against its slot. res = [total bytes, adler, bad chunks].
    #[kernel]
    pub unsafe fn png_offsets(nch: u32, total: u32, chunk: u32, slot: u32, meta: *const u32,
                              offs: *mut u32, res: *mut u32) {
        static mut SUM: SharedArray<u32, 1024> = SharedArray::UNINIT;
        static mut ADL: SharedArray<u32, 1024> = SharedArray::UNINIT;
        static mut LEN: SharedArray<u32, 1024> = SharedArray::UNINIT;
        let (sum, adl, lenp) = (SharedArray::as_raw_mut_ptr(&raw mut SUM), SharedArray::as_raw_mut_ptr(&raw mut ADL),
                                SharedArray::as_raw_mut_ptr(&raw mut LEN));
        let t = thread::threadIdx_x() as usize;
        let n = nch as usize;
        let per = (n + 1023) / 1024;
        let a = if t * per < n { t * per } else { n };
        let b = if a + per < n { a + per } else { n };
        let (mut s, mut ad, mut ln, mut bad) = (0u32, 1u32, 0usize, 0u32);
        for c in a..b {
            let size = *meta.add(2 * c);
            if size == 0 || size > slot { bad += 1; }
            s += if size > slot { slot } else { size };
            let (rem, ch) = (total as usize - c * chunk as usize, chunk as usize);
            let l = if rem < ch { rem } else { ch };
            ad = pe_adler_combine(ad, *meta.add(2 * c + 1), l);
            ln += l;
        }
        *sum.add(t) = s; *adl.add(t) = ad; *lenp.add(t) = ln as u32;
        if bad > 0 { (&*(res.add(2) as *const DeviceAtomicU32)).fetch_add(bad, AtomicOrdering::Relaxed); }
        thread::sync_threads();
        if t == 0 {
            let (mut acc, mut adler) = (0u32, 1u32);
            for j in 0..1024 {
                let v = *sum.add(j);
                *sum.add(j) = acc; acc += v;
                adler = pe_adler_combine(adler, *adl.add(j), *lenp.add(j) as usize);
            }
            *res = acc; *res.add(1) = adler;
        }
        thread::sync_threads();
        let mut o = *sum.add(t);
        for c in a..b {
            *offs.add(c) = o;
            let size = *meta.add(2 * c);
            o += if size > slot { slot } else { size };
        }
    }

    /// Pack the per-chunk slots back to back: 32 threads per chunk, word-strided copy.
    #[kernel]
    pub unsafe fn png_gather(nch: u32, slot: u32, out: *const u8, meta: *const u32, offs: *const u32,
                             dst: *mut u8) {
        let t = thread::index_1d().get();
        let (c, lane) = (t / 32, t % 32);
        if c < nch as usize {
            let size = *meta.add(2 * c) as usize;
            let size = if size > slot as usize { slot as usize } else { size };
            let src = out.add(c * slot as usize);
            let d = dst.add(*offs.add(c) as usize);
            let mut j = lane;
            while j < size { *d.add(j) = *src.add(j); j += 32; }
        }
    }
}

fn main() {}

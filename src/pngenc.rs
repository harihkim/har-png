// PNG filtering + chunk-parallel DEFLATE, shared by the CPU (rayon) and the GPU
// (cuda-oxide, one thread per chunk). `core` only: raw pointers, fixed arrays, no heap.
//
// The filtered image stream is cut into independent chunks. Each chunk becomes a
// deflate segment with its own dynamic Huffman code (or a stored block if that is
// smaller) and ends on a byte boundary (empty stored block = zlib's sync flush), so
// the segments concatenate into one zlib stream. The host adds the zlib header, a
// final empty block, the Adler-32 (combined from per-chunk values) and the PNG chunks.

/// Largest hash table (entries); a chunk uses `pe_hash_bits(chunk)` bits of it.
const PE_HASH_MAX_BITS: u32 = 15;
// zlib level-6 matcher heuristics (deflate.c configuration_table):
const PE_NICE: usize = 128;    // stop searching once a match is this long
const PE_GOOD: usize = 8;      // previous match this long -> search the next position 4x less
const PE_MAX_LAZY: usize = 16; // previous match this long -> don't look one byte ahead at all
const PE_NONE16: u16 = 0xffff;
const PE_NONE32: u32 = 0xffff_ffff;
/// Threads per chunk in the block-cooperative GPU deflate (`png_deflate_coop`).
const PE_COOP: usize = 128;
/// Output slot per chunk must hold `chunk + PE_SLACK` bytes.
const PE_SLACK: usize = 64;

const PE_LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
                                67, 83, 99, 115, 131, 163, 195, 227, 258];
const PE_LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const PE_DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const PE_DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                 12, 12, 13, 13];
const PE_CL_ORDER: [u8; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// ---------------------------------------------------------------- PNG filtering
#[inline(always)]
fn pe_paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

#[inline(always)]
fn pe_filt(f: u32, x: i32, a: i32, b: i32, c: i32) -> i32 {
    match f { 0 => x, 1 => x - a, 2 => x - b, 3 => x - ((a + b) >> 1), _ => x - pe_paeth(a, b, c) }
}

/// Filter one 8-bit row (`rowlen` bytes, `bpp` = 3 RGB / 4 RGBA): picks the filter with the smallest
/// sum of |signed residual| (libpng's heuristic) and writes type byte + residuals to `out`.
/// `prev` is null for the first row.
unsafe fn pe_filter_row(cur: *const u8, prev: *const u8, rowlen: usize, bpp: usize, out: *mut u8) {
    let mut sums = [0u32; 5];
    let has_prev = !prev.is_null();
    for i in 0..rowlen {
        let x = *cur.add(i) as i32;
        let a = if i >= bpp { *cur.add(i - bpp) as i32 } else { 0 };
        let b = if has_prev { *prev.add(i) as i32 } else { 0 };
        let c = if has_prev && i >= bpp { *prev.add(i - bpp) as i32 } else { 0 };
        for f in 0..5u32 {
            sums[f as usize] += ((pe_filt(f, x, a, b, c) & 0xff) as u8 as i8 as i32).unsigned_abs();
        }
    }
    let mut best = 0u32;
    for f in 1..5u32 { if sums[f as usize] < sums[best as usize] { best = f; } }
    *out = best as u8;
    for i in 0..rowlen {
        let x = *cur.add(i) as i32;
        let a = if i >= bpp { *cur.add(i - bpp) as i32 } else { 0 };
        let b = if has_prev { *prev.add(i) as i32 } else { 0 };
        let c = if has_prev && i >= bpp { *prev.add(i - bpp) as i32 } else { 0 };
        *out.add(1 + i) = (pe_filt(best, x, a, b, c) & 0xff) as u8;
    }
}

/// Filter one row with a chosen policy: mode 0..=4 = that filter on every row (fpng uses Up = 2),
/// 5 = libpng's minimum sum of |signed residual| (`pe_filter_row`), 6 = minimum estimated code
/// length, `cost[v]` = bits*16 of residual byte v (from a first pass's histogram, `pe_cost_table`).
unsafe fn pe_filter_row_mode(cur: *const u8, prev: *const u8, rowlen: usize, bpp: usize, out: *mut u8,
                             mode: u32, cost: *const u16) {
    if mode == 5 { return pe_filter_row(cur, prev, rowlen, bpp, out); }
    let has_prev = !prev.is_null();
    let mut best = mode;
    if mode == 6 {
        let mut sums = [0u32; 5];
        for i in 0..rowlen {
            let x = *cur.add(i) as i32;
            let a = if i >= bpp { *cur.add(i - bpp) as i32 } else { 0 };
            let b = if has_prev { *prev.add(i) as i32 } else { 0 };
            let c = if has_prev && i >= bpp { *prev.add(i - bpp) as i32 } else { 0 };
            for f in 0..5u32 { sums[f as usize] += *cost.add((pe_filt(f, x, a, b, c) & 0xff) as usize) as u32; }
        }
        best = 0;
        for f in 1..5u32 { if sums[f as usize] < sums[best as usize] { best = f; } }
    }
    *out = best as u8;
    for i in 0..rowlen {
        let x = *cur.add(i) as i32;
        let a = if i >= bpp { *cur.add(i - bpp) as i32 } else { 0 };
        let b = if has_prev { *prev.add(i) as i32 } else { 0 };
        let c = if has_prev && i >= bpp { *prev.add(i - bpp) as i32 } else { 0 };
        *out.add(1 + i) = (pe_filt(best, x, a, b, c) & 0xff) as u8;
    }
}

/// log2(x) in Q4 fixed point (x >= 1), integer only so the CPU and GPU agree bit for bit.
fn pe_log2_q4(x: u64) -> u32 {
    let ip = 63 - x.leading_zeros();
    let mut y = if ip >= 16 { x >> (ip - 16) } else { x << (16 - ip) }; // [2^16, 2^17)
    let mut r = ip << 4;
    for k in (0..4).rev() {
        y = (y * y) >> 16;
        if y >= 1 << 17 { y >>= 1; r |= 1 << k; }
    }
    r
}

/// Code-length estimate (bits*16, 1..15 bits) of each residual byte from its histogram (+1 each).
unsafe fn pe_cost_from_hist(hist: *const u32, cost: *mut u16) {
    let mut n = 0u64;
    for v in 0..256 { n += *hist.add(v) as u64 + 1; }
    let ln = pe_log2_q4(n);
    for v in 0..256 {
        let l = pe_log2_q4(*hist.add(v) as u64 + 1);
        let c = if ln > l { ln - l } else { 0 };
        *cost.add(v) = if c < 16 { 16 } else if c > 240 { 240 } else { c } as u16;
    }
}

// ---------------------------------------------------------------- checksums
unsafe fn pe_adler(p: *const u8, n: usize) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    let mut i = 0;
    while i < n {
        let end = if i + 5552 < n { i + 5552 } else { n };
        while i < end { a += *p.add(i) as u32; b += a; i += 1; }
        a %= 65521; b %= 65521;
    }
    (b << 16) | a
}

/// zlib's adler32_combine: checksum of A‖B from adler(A), adler(B), len(B).
/// Altered Rust port of zlib's `adler32_combine` (zlib licence; see THIRD_PARTY_NOTICES.md).
fn pe_adler_combine(a1: u32, a2: u32, len2: usize) -> u32 {
    const BASE: u32 = 65521;
    let rem = (len2 % BASE as usize) as u32;
    let mut sum1 = a1 & 0xffff;
    let mut sum2 = ((rem as u64 * sum1 as u64) % BASE as u64) as u32;
    sum1 += (a2 & 0xffff) + BASE - 1;
    sum2 += ((a1 >> 16) & 0xffff) + ((a2 >> 16) & 0xffff) + BASE - rem;
    if sum1 >= BASE { sum1 -= BASE; }
    if sum1 >= BASE { sum1 -= BASE; }
    if sum2 >= BASE << 1 { sum2 -= BASE << 1; }
    if sum2 >= BASE { sum2 -= BASE; }
    sum1 | (sum2 << 16)
}

// ---------------------------------------------------------------- bit writer
struct PeBits { out: *mut u8, pos: usize, acc: u64, n: u32 }
impl PeBits {
    #[inline(always)]
    unsafe fn put(&mut self, bits: u32, n: u32) {
        self.acc |= (bits as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            *self.out.add(self.pos) = self.acc as u8;
            self.pos += 1; self.acc >>= 8; self.n -= 8;
        }
    }
    #[inline(always)]
    unsafe fn align(&mut self) { if self.n > 0 { let k = 8 - self.n; self.put(0, k); } }
}

// ---------------------------------------------------------------- Huffman codes
/// Length-limited Huffman code lengths (miniz's method: Moffat-Katajainen in-place
/// minimum-redundancy lengths, then a Kraft fix-up). At least two symbols get a code
/// so every code is complete (zlib rejects incomplete literal/length codes).
/// Ported from miniz's `tdefl_calculate_minimum_redundancy` and
/// `tdefl_huffman_enforce_max_code_size` (MIT; see THIRD_PARTY_NOTICES.md).
unsafe fn pe_huff_lengths(freq: *const u32, n: usize, maxlen: u32, lens: *mut u8) {
    let mut key = [0u32; 288];
    let mut sym = [0u16; 288];
    let mut m = 0usize;
    for s in 0..n {
        *lens.add(s) = 0;
        if *freq.add(s) > 0 { key[m] = *freq.add(s); sym[m] = s as u16; m += 1; }
    }
    let mut s = 0usize;
    while m < 2 {
        if *freq.add(s) == 0 { key[m] = 1; sym[m] = s as u16; m += 1; }
        s += 1;
    }
    // insertion sort, ascending frequency
    for i in 1..m {
        let (k, y) = (key[i], sym[i]);
        let mut j = i;
        while j > 0 && key[j - 1] > k { key[j] = key[j - 1]; sym[j] = sym[j - 1]; j -= 1; }
        key[j] = k; sym[j] = y;
    }
    // Moffat-Katajainen: key[] becomes code lengths (sorted order)
    let n2 = m as i32;
    key[0] += key[1];
    let (mut root, mut leaf) = (0i32, 2i32);
    let mut next = 1i32;
    while next < n2 - 1 {
        if leaf >= n2 || key[root as usize] < key[leaf as usize] {
            key[next as usize] = key[root as usize]; key[root as usize] = next as u32; root += 1;
        } else { key[next as usize] = key[leaf as usize]; leaf += 1; }
        if leaf >= n2 || (root < next && key[root as usize] < key[leaf as usize]) {
            key[next as usize] += key[root as usize]; key[root as usize] = next as u32; root += 1;
        } else { key[next as usize] += key[leaf as usize]; leaf += 1; }
        next += 1;
    }
    key[(n2 - 2) as usize] = 0;
    let mut nx = n2 - 3;
    while nx >= 0 { key[nx as usize] = key[key[nx as usize] as usize] + 1; nx -= 1; }
    let (mut avbl, mut used, mut dpth) = (1i32, 0i32, 0u32);
    let (mut root, mut next) = (n2 - 2, n2 - 1);
    while avbl > 0 {
        while root >= 0 && key[root as usize] == dpth { used += 1; root -= 1; }
        while avbl > used { key[next as usize] = dpth; next -= 1; avbl -= 1; }
        avbl = 2 * used; dpth += 1; used = 0;
    }
    // count per length, enforce maxlen
    let mut num = [0u32; 33];
    for i in 0..m { let l = if key[i] > 32 { 32 } else { key[i] }; num[l as usize] += 1; }
    for l in (maxlen + 1) as usize..33 { num[maxlen as usize] += num[l]; num[l] = 0; }
    let mut total = 0u32;
    for l in 1..=maxlen as usize { total += num[l] << (maxlen as usize - l); }
    while total != 1u32 << maxlen {
        num[maxlen as usize] -= 1;
        let mut l = maxlen as usize - 1;
        while l > 0 { if num[l] > 0 { num[l] -= 1; num[l + 1] += 2; break; } l -= 1; }
        total -= 1;
    }
    // most frequent symbols get the shortest codes
    let mut j = m;
    for l in 1..=maxlen as usize {
        let mut k = num[l];
        while k > 0 { j -= 1; *lens.add(sym[j] as usize) = l as u8; k -= 1; }
    }
}

/// Canonical codes, bit-reversed for deflate's LSB-first bit order.
unsafe fn pe_codes(lens: *const u8, n: usize, codes: *mut u16) {
    let mut cnt = [0u32; 16];
    for s in 0..n { cnt[*lens.add(s) as usize] += 1; }
    cnt[0] = 0;
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for b in 1..16 { code = (code + cnt[b - 1]) << 1; next[b] = code; }
    for s in 0..n {
        let l = *lens.add(s) as u32;
        *codes.add(s) = 0;
        if l > 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            let mut r = 0u32;
            for k in 0..l { r |= ((c >> k) & 1) << (l - 1 - k); }
            *codes.add(s) = r as u16;
        }
    }
}

#[inline(always)]
fn pe_len_code(len: u32) -> usize {
    let mut i = 28;
    while PE_LEN_BASE[i] as u32 > len { i -= 1; }
    i
}
#[inline(always)]
fn pe_dist_code(d: u32) -> usize {
    let mut i = 29;
    while PE_DIST_BASE[i] as u32 > d { i -= 1; }
    i
}
#[inline(always)]
unsafe fn pe_hash(p: *const u8, bits: u32) -> usize {
    let v = (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16);
    (v.wrapping_mul(2654435761) >> (32 - bits)) as usize
}

/// Hash-table size for a chunk: about half the chunk length, 2^10 .. 2^15 entries.
fn pe_hash_bits(chunk: usize) -> u32 {
    let mut b = 10u32;
    while b < PE_HASH_MAX_BITS && (2usize << b) < chunk { b += 1; }
    b
}

/// Insert position p into the hash chains (if 3 bytes remain).
#[inline(always)]
unsafe fn pe_insert(src: *const u8, n: usize, p: usize, head: *mut u32, prev: *mut u16, hb: u32) {
    if p + 3 <= n {
        let h = pe_hash(src.add(p), hb);
        let c = *head.add(h);
        *prev.add(p) = if c == PE_NONE32 { PE_NONE16 } else { c as u16 };
        *head.add(h) = p as u32;
    }
}

/// Insert position i and return the longest earlier match (len, dist) that is longer than
/// `min_len` (zlib's prev_length trick: most candidates fail the first byte test); else (0, 0).
#[inline(always)]
unsafe fn pe_find(src: *const u8, n: usize, i: usize, head: *mut u32, prev: *mut u16, hb: u32,
                  max_chain: u32, min_len: usize, min_match: usize) -> (usize, usize) {
    if i + 3 > n { return (0, 0); }
    let h = pe_hash(src.add(i), hb);
    let mut cand = *head.add(h);
    *prev.add(i) = if cand == PE_NONE32 { PE_NONE16 } else { cand as u16 };
    *head.add(h) = i as u32;
    let maxlen = if n - i < 258 { n - i } else { 258 };
    let floor = if min_match > 3 { min_match - 1 } else { 2 };
    let (mut best_len, mut best_dist) = (if min_len > floor { min_len } else { floor }, 0usize);
    if best_len >= maxlen { return (0, 0); }
    let mut chain = 0u32;
    while cand != PE_NONE32 && chain < max_chain {
        let c = cand as usize;
        let dist = i - c;
        if dist > 32768 { break; }
        if best_len < maxlen && *src.add(c + best_len) == *src.add(i + best_len) {
            let mut l = 0usize;
            while l < maxlen && *src.add(c + l) == *src.add(i + l) { l += 1; }
            if l > best_len {
                best_len = l; best_dist = dist;
                if l >= PE_NICE || l == maxlen { break; }
            }
        }
        let p = *prev.add(c);
        cand = if p == PE_NONE16 { PE_NONE32 } else { p as u32 };
        chain += 1;
    }
    // zlib's TOO_FAR: a 3-byte match far away costs more bits than three literals
    if best_dist == 0 || (best_len == 3 && best_dist > 4096) { (0, 0) } else { (best_len, best_dist) }
}


// ---------------------------------------------------------------- one dynamic block
/// Anything that takes deflate bits LSB-first.
trait PePut { unsafe fn put(&mut self, bits: u32, n: u32); }
impl PePut for PeBits {
    #[inline(always)]
    unsafe fn put(&mut self, bits: u32, n: u32) { PeBits::put(self, bits, n) }
}

/// The Huffman tables and header of one dynamic block.
struct PeBlock {
    ll: [u8; 286], ld: [u8; 30], lc: [u8; 19],
    cl: [u16; 286], cd: [u16; 30], cc: [u16; 19],
    lut_l: [u32; 286], lut_d: [u32; 30], // code | length << 16, for the token writers
    ops: [u16; 316], nops: usize,        // run-length coded code lengths: sym | extra << 5
    hlit: usize, hdist: usize, hclen: usize,
}
impl PeBlock {
    fn new() -> Self {
        PeBlock { ll: [0; 286], ld: [0; 30], lc: [0; 19], cl: [0; 286], cd: [0; 30], cc: [0; 19],
                  lut_l: [0; 286], lut_d: [0; 30], ops: [0; 316], nops: 0, hlit: 0, hdist: 0, hclen: 0 }
    }
}

/// Build the block's Huffman codes from symbol frequencies (sets fl[256] = 1 for end-of-block).
/// Returns (header bits incl. the 3-bit block type, data bits incl. end-of-block).
unsafe fn pe_block_plan(fl: *mut u32, fd: *const u32, b: &mut PeBlock) -> (u64, u64) {
    *fl.add(256) = 1;
    pe_huff_lengths(fl, 286, 15, b.ll.as_mut_ptr());
    pe_huff_lengths(fd, 30, 15, b.ld.as_mut_ptr());
    let mut hlit = 286usize;
    while hlit > 257 && b.ll[hlit - 1] == 0 { hlit -= 1; }
    let mut hdist = 30usize;
    while hdist > 1 && b.ld[hdist - 1] == 0 { hdist -= 1; }

    // run-length code the code lengths (symbols 16/17/18)
    let mut all = [0u8; 316];
    for s in 0..hlit { all[s] = b.ll[s]; }
    for s in 0..hdist { all[hlit + s] = b.ld[s]; }
    let tot = hlit + hdist;
    let mut nops = 0usize;
    let mut fc = [0u32; 19];
    let mut k = 0usize;
    while k < tot {
        let v = all[k];
        let mut run = 1usize;
        while k + run < tot && all[k + run] == v { run += 1; }
        if v == 0 && run >= 11 {
            let r = if run > 138 { 138 } else { run };
            b.ops[nops] = 18 | (((r - 11) as u16) << 5); nops += 1; fc[18] += 1; k += r;
        } else if v == 0 && run >= 3 {
            b.ops[nops] = 17 | (((run - 3) as u16) << 5); nops += 1; fc[17] += 1; k += run;
        } else {
            b.ops[nops] = v as u16; nops += 1; fc[v as usize] += 1;
            let mut rem = run - 1;
            if v != 0 {
                while rem >= 3 {
                    let r = if rem > 6 { 6 } else { rem };
                    b.ops[nops] = 16 | (((r - 3) as u16) << 5); nops += 1; fc[16] += 1; rem -= r;
                }
            }
            while rem > 0 { b.ops[nops] = v as u16; nops += 1; fc[v as usize] += 1; rem -= 1; }
            k += run;
        }
    }
    pe_huff_lengths(fc.as_ptr(), 19, 7, b.lc.as_mut_ptr());
    let mut hclen = 19usize;
    while hclen > 4 && b.lc[PE_CL_ORDER[hclen - 1] as usize] == 0 { hclen -= 1; }
    b.nops = nops; b.hlit = hlit; b.hdist = hdist; b.hclen = hclen;

    pe_codes(b.ll.as_ptr(), 286, b.cl.as_mut_ptr());
    pe_codes(b.ld.as_ptr(), 30, b.cd.as_mut_ptr());
    pe_codes(b.lc.as_ptr(), 19, b.cc.as_mut_ptr());
    for s in 0..286 { b.lut_l[s] = b.cl[s] as u32 | ((b.ll[s] as u32) << 16); }
    for s in 0..30 { b.lut_d[s] = b.cd[s] as u32 | ((b.ld[s] as u32) << 16); }

    let mut hdr: u64 = 3 + 14 + 3 * hclen as u64;
    for o in 0..nops {
        let s = (b.ops[o] & 31) as usize;
        hdr += b.lc[s] as u64 + match s { 16 => 2, 17 => 3, 18 => 7, _ => 0 };
    }
    let mut data: u64 = 0;
    for s in 0..286 {
        let f = *fl.add(s);
        if f > 0 {
            let extra = if s >= 257 { PE_LEN_EXTRA[s - 257] as u64 } else { 0 };
            data += f as u64 * (b.ll[s] as u64 + extra);
        }
    }
    for s in 0..30 {
        let f = *fd.add(s);
        if f > 0 { data += f as u64 * (b.ld[s] as u64 + PE_DIST_EXTRA[s] as u64); }
    }
    (hdr, data)
}

/// Block type + the code-length tables (`hdr` bits of pe_block_plan).
unsafe fn pe_block_header<W: PePut>(b: &PeBlock, w: &mut W) {
    w.put(0, 1); w.put(2, 2);
    w.put((b.hlit - 257) as u32, 5); w.put((b.hdist - 1) as u32, 5); w.put((b.hclen - 4) as u32, 4);
    for j in 0..b.hclen { w.put(b.lc[PE_CL_ORDER[j] as usize] as u32, 3); }
    for o in 0..b.nops {
        let s = (b.ops[o] & 31) as usize;
        let e = (b.ops[o] >> 5) as u32;
        w.put(b.cc[s] as u32, b.lc[s] as u32);
        match s { 16 => w.put(e, 2), 17 => w.put(e, 3), 18 => w.put(e, 7), _ => {} }
    }
}

/// Bits of one token (literal byte, or 0x8000_0000 | len << 16 | dist).
#[inline(always)]
unsafe fn pe_tok_bits(tk: u32, lut_l: *const u32, lut_d: *const u32) -> u32 {
    if tk & 0x8000_0000 == 0 { return *lut_l.add(tk as usize) >> 16; }
    let len = (tk >> 16) & 0x1ff;
    let c = pe_len_code(len);
    let d = pe_dist_code(tk & 0xffff);
    (*lut_l.add(257 + c) >> 16) + PE_LEN_EXTRA[c] as u32 + (*lut_d.add(d) >> 16) + PE_DIST_EXTRA[d] as u32
}

#[inline(always)]
unsafe fn pe_put_tok<W: PePut>(w: &mut W, tk: u32, lut_l: *const u32, lut_d: *const u32) {
    if tk & 0x8000_0000 == 0 {
        let e = *lut_l.add(tk as usize);
        w.put(e & 0xffff, e >> 16);
        return;
    }
    let len = (tk >> 16) & 0x1ff;
    let dist = tk & 0xffff;
    let c = pe_len_code(len);
    let e = *lut_l.add(257 + c);
    w.put(e & 0xffff, e >> 16);
    if PE_LEN_EXTRA[c] > 0 { w.put(len - PE_LEN_BASE[c] as u32, PE_LEN_EXTRA[c] as u32); }
    let d = pe_dist_code(dist);
    let e = *lut_d.add(d);
    w.put(e & 0xffff, e >> 16);
    if PE_DIST_EXTRA[d] > 0 { w.put(dist - PE_DIST_BASE[d] as u32, PE_DIST_EXTRA[d] as u32); }
}

/// Next token of the hash-free parse at i (Huffman only, or byte runs as distance-1 matches
/// when min_run >= 3, then repeated pixels as distance-`pix` matches; pix 0 = off).
/// When `back` is set, the `pix` bytes before `src` are readable and already in the stream.
#[inline(always)]
unsafe fn pe_rle_tok(src: *const u8, i: usize, end: usize, min_run: usize, back: bool, pix: usize) -> (u32, usize) {
    if min_run >= 3 && (i > 0 || back) {
        let pb = *src.offset(i as isize - 1);
        let lim = if end - i < 258 { end - i } else { 258 };
        let mut r = 0usize;
        while r < lim && *src.add(i + r) == pb { r += 1; }
        if r >= min_run { return (0x8000_0000 | ((r as u32) << 16) | 1, r); }
        // repeated pixel: distance = bytes per pixel (fpng's idea; 3 for RGB, 4 for RGBA)
        if pix > 1 && (i >= pix || back) {
            let mut rp = 0usize;
            while rp < lim && *src.add(i + rp) == *src.offset((i + rp) as isize - pix as isize) { rp += 1; }
            if rp >= min_run { return (0x8000_0000 | ((rp as u32) << 16) | pix as u32, rp); }
        }
    }
    (*src.add(i) as u32, 1)
}

// ---------------------------------------------------------------- one chunk
/// Compress `src[0..n]` into `out` as a non-final deflate segment that ends byte-aligned.
/// The `pre` bytes before `src` are readable and used as dictionary (pre + n <= 65535).
/// Scratch: `head` (2^hb u32), `prev` (pre + n u16), `toks` (n u32).
/// `max_chain`: hash-chain candidates tried per position (8 ~ zlib level 4, 128 ~ level 6+);
/// 0 = Huffman only (zlib Z_HUFFMAN_ONLY, nvCOMP Deflate algorithm 0).
/// `min_match`: shortest match taken (3 = zlib default, 6 = Z_FILTERED, libpng's choice).
/// `pix`: bytes per pixel for the hash-free parse's repeated-pixel runs (0 = off).
/// Returns the number of bytes written (<= n + PE_SLACK).
unsafe fn pe_deflate_chunk(src: *const u8, n: usize, pre: usize, head: *mut u32, prev: *mut u16,
                           toks: *mut u32, out: *mut u8, max_chain: u32, hb: u32,
                           min_match: usize, pix: usize) -> usize {
    if max_chain > 0 { for i in 0..(1usize << hb) { *head.add(i) = PE_NONE32; } }
    // prime the dictionary with the `pre` bytes before the chunk (pigz's trick): matches may
    // reach back into them, so the chunk still sees the previous image row
    let chunk_src = src;
    let src = src.sub(pre);
    let end = pre + n;
    if max_chain > 0 { for p in 0..pre { pe_insert(src, end, p, head, prev, hb); } }
    let mut fl = [0u32; 286];
    let mut fd = [0u32; 30];
    let mut nt = 0usize;
    // ---- LZ77 with hash chains and one-step lazy matching (as zlib levels 4+)
    let mut i = pre;
    if max_chain == 0 {
        // no hash search. min_match 0: Huffman only (zlib Z_HUFFMAN_ONLY, nvCOMP Deflate algorithm 0);
        // min_match k >= 3: also runs of >= k repeated bytes as distance-1 matches (zlib Z_RLE)
        while i < end {
            let (tk, adv) = pe_rle_tok(src, i, end, min_match, false, pix);
            *toks.add(nt) = tk; nt += 1;
            if tk & 0x8000_0000 == 0 { fl[tk as usize] += 1; }
            else { fl[257 + pe_len_code((tk >> 16) & 0x1ff)] += 1; fd[pe_dist_code(tk & 0xffff)] += 1; }
            i += adv;
        }
    }
    let (mut cl, mut cd) = if i < end { pe_find(src, end, pre, head, prev, hb, max_chain, 0, min_match) } else { (0, 0) };
    while i < end {
        if cl >= 3 {
            let mut skip_from = i + 1;
            if cl < PE_MAX_LAZY && i + 1 < end {
                let ch = if cl >= PE_GOOD { max_chain >> 2 } else { max_chain };
                let (nl, nd) = pe_find(src, end, i + 1, head, prev, hb, if ch > 0 { ch } else { 1 }, cl, min_match);
                if nl > cl {
                    let b = *src.add(i) as u32;
                    *toks.add(nt) = b; fl[b as usize] += 1; nt += 1;
                    i += 1; cl = nl; cd = nd;
                    continue;
                }
                skip_from = i + 2; // i + 1 is already in the hash table
            }
            *toks.add(nt) = 0x8000_0000 | ((cl as u32) << 16) | cd as u32; nt += 1;
            fl[257 + pe_len_code(cl as u32)] += 1;
            fd[pe_dist_code(cd as u32)] += 1;
            let mut p = skip_from;
            while p < i + cl { pe_insert(src, end, p, head, prev, hb); p += 1; }
            i += cl;
        } else {
            let b = *src.add(i) as u32;
            *toks.add(nt) = b; fl[b as usize] += 1; nt += 1;
            i += 1;
        }
        if i < end { let r = pe_find(src, end, i, head, prev, hb, max_chain, 0, min_match); cl = r.0; cd = r.1; }
    }
    fl[256] = 1;

    let mut blk = PeBlock::new();
    let (hdr, data) = pe_block_plan(fl.as_mut_ptr(), fd.as_ptr(), &mut blk);
    let dyn_bytes = (hdr + data + 7) / 8 + 5; // + sync flush
    let mut w = PeBits { out, pos: 0, acc: 0, n: 0 };
    if dyn_bytes >= (n + 5) as u64 {
        // stored block: BFINAL=0 BTYPE=00, aligned LEN/NLEN, raw bytes (ends aligned)
        w.put(0, 3); w.align();
        w.put(n as u32 & 0xffff, 16); w.put(!(n as u32) & 0xffff, 16);
        for j in 0..n { *out.add(w.pos + j) = *chunk_src.add(j); }
        return w.pos + n;
    }
    pe_block_header(&blk, &mut w);
    for t in 0..nt { pe_put_tok(&mut w, *toks.add(t), blk.lut_l.as_ptr(), blk.lut_d.as_ptr()); }
    w.put(blk.cl[256] as u32, blk.ll[256] as u32);
    // sync flush: empty stored block -> byte aligned
    w.put(0, 3); w.align();
    w.put(0, 16); w.put(0xffff, 16);
    w.pos
}

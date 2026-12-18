// Host side of the PNG encoders: PNG/zlib assembly, CPU encoders (rayon).
// Include after pngenc.rs. Needs crates: rayon, flate2, crc32fast.

/// Bytes of filtered stream per deflate chunk (one GPU thread / one rayon task each).
const PE_CHUNK: usize = 8192;

/// Filter an RGB8 (bpp 3) or RGBA8 (bpp 4) image, rows in parallel, into the PNG raw stream: h * (1 + bpp*w) bytes.
fn pe_filter_image(rgb: &[u8], w: usize, h: usize, bpp: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let rl = bpp * w;
    let mut out = vec![0u8; h * (rl + 1)];
    out.par_chunks_mut(rl + 1).enumerate().for_each(|(y, o)| unsafe {
        let prev = if y == 0 { std::ptr::null() } else { rgb.as_ptr().add((y - 1) * rl) };
        pe_filter_row(rgb.as_ptr().add(y * rl), prev, rl, bpp, o.as_mut_ptr());
    });
    out
}

/// Filter with a row policy (see `pe_filter_row_mode`); `cost` is used by mode 6.
fn pe_filter_image_mode(rgb: &[u8], w: usize, h: usize, bpp: usize, mode: u32, cost: &[u16; 256]) -> Vec<u8> {
    use rayon::prelude::*;
    let rl = bpp * w;
    let mut out = vec![0u8; h * (rl + 1)];
    out.par_chunks_mut(rl + 1).enumerate().for_each(|(y, o)| unsafe {
        let prev = if y == 0 { std::ptr::null() } else { rgb.as_ptr().add((y - 1) * rl) };
        pe_filter_row_mode(rgb.as_ptr().add(y * rl), prev, rl, bpp, o.as_mut_ptr(), mode, cost.as_ptr());
    });
    out
}

/// Estimated code length (bits*16) of each residual byte value in a filtered stream.
fn pe_cost_table(raw: &[u8], rowlen: usize) -> [u16; 256] {
    let mut hist = [0u32; 256];
    for row in raw.chunks(rowlen + 1) { for &v in &row[1..] { hist[v as usize] += 1; } }
    let mut c = [0u16; 256];
    unsafe { pe_cost_from_hist(hist.as_ptr(), c.as_mut_ptr()) };
    c
}

/// The production filter: libpng's heuristic, then rows re-chosen by estimated code length.
fn pe_filter_image_cost(rgb: &[u8], w: usize, h: usize, bpp: usize) -> Vec<u8> {
    let sad = pe_filter_image(rgb, w, h, bpp);
    pe_filter_image_mode(rgb, w, h, bpp, 6, &pe_cost_table(&sad, bpp * w))
}

/// Adler-32 of the whole stream from per-segment (adler, len), in order.
fn pe_adler_all(parts: &[(u32, usize)]) -> u32 {
    parts.iter().fold(1u32, |a, &(b, n)| pe_adler_combine(a, b, n))
}

/// Our chunked deflate on the CPU: the exact code the GPU kernel runs, one rayon task per chunk.
fn pe_deflate_cpu(raw: &[u8], chunk: usize, max_chain: u32, prime: usize, min_match: usize, pix: usize) -> (Vec<Vec<u8>>, u32) {
    use rayon::prelude::*;
    let r: Vec<(Vec<u8>, u32, usize)> = raw.par_chunks(chunk).enumerate().map_init(
        || (vec![0u32; 1 << pe_hash_bits(chunk + prime)], vec![0u16; prime + chunk], vec![0u32; chunk]),
        |(head, prev, toks), (ci, c)| {
            let mut out = vec![0u8; c.len() + PE_SLACK];
            let pre = prime.min(ci * chunk);
            let n = unsafe { pe_deflate_chunk(c.as_ptr(), c.len(), pre, head.as_mut_ptr(), prev.as_mut_ptr(),
                                              toks.as_mut_ptr(), out.as_mut_ptr(), max_chain,
                                              pe_hash_bits(chunk + prime), min_match, pix) };
            out.truncate(n);
            (out, unsafe { pe_adler(c.as_ptr(), c.len()) }, c.len())
        }).collect();
    let adler = pe_adler_all(&r.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>());
    (r.into_iter().map(|x| x.0).collect(), adler)
}

/// zlib (via flate2) on bands in parallel, each ending in a sync flush.
fn pe_deflate_flate2(raw: &[u8], band: usize, level: u32) -> (Vec<Vec<u8>>, u32) {
    use rayon::prelude::*;
    let r: Vec<(Vec<u8>, u32, usize)> = raw.par_chunks(band).map(|c| {
        let mut z = flate2::Compress::new(flate2::Compression::new(level), false);
        let mut out = Vec::with_capacity(c.len() + c.len() / 8 + 4096);
        z.compress_vec(c, &mut out, flate2::FlushCompress::Sync).unwrap();
        assert_eq!(z.total_in() as usize, c.len(), "flate2 band not fully consumed");
        (out, unsafe { pe_adler(c.as_ptr(), c.len()) }, c.len())
    }).collect();
    let adler = pe_adler_all(&r.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>());
    (r.into_iter().map(|x| x.0).collect(), adler)
}

/// Write an RGB8 (bpp 3) or RGBA8 (bpp 4) PNG whose IDAT is: zlib header, `segs` (byte-aligned, non-final deflate
/// segments), a final empty block, Adler-32. Returns the file size.
fn pe_write_png<S: AsRef<[u8]>>(path: &str, w: usize, h: usize, bpp: usize, segs: &[S], adler: u32)
                                -> std::io::Result<usize> {
    use std::io::Write;
    let mut f = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(path)?);
    let mut total = 8usize;
    f.write_all(b"\x89PNG\r\n\x1a\n")?;
    let mut chunk = |f: &mut std::io::BufWriter<std::fs::File>, ty: &[u8; 4], parts: &[&[u8]]|
                     -> std::io::Result<()> {
        let len: usize = parts.iter().map(|p| p.len()).sum();
        let mut crc = crc32fast::Hasher::new();
        crc.update(ty);
        for p in parts { crc.update(p); }
        f.write_all(&(len as u32).to_be_bytes())?;
        f.write_all(ty)?;
        for p in parts { f.write_all(p)?; }
        f.write_all(&crc.finalize().to_be_bytes())?;
        total += len + 12;
        Ok(())
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    let color = if bpp == 4 { 6 } else { 2 }; // RGBA8 / RGB8
    ihdr.extend_from_slice(&[8, color, 0, 0, 0]); // 8-bit, deflate, adaptive filters, no interlace
    chunk(&mut f, b"IHDR", &[&ihdr])?;
    let tail = [0x03u8, 0x00, (adler >> 24) as u8, (adler >> 16) as u8, (adler >> 8) as u8, adler as u8];
    let mut parts: Vec<&[u8]> = Vec::with_capacity(segs.len() + 2);
    parts.push(&[0x78, 0x01]);
    for s in segs { parts.push(s.as_ref()); }
    parts.push(&tail);
    chunk(&mut f, b"IDAT", &parts)?;
    chunk(&mut f, b"IEND", &[])?;
    f.flush()?;
    Ok(total)
}

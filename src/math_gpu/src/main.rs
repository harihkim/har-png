//! "Made of math": strange-attractor particle film on the GPU with NVIDIA CUDA Rust.
//!   cuda-oxide (simt/): particle integration + atomic splatting
//!   cutile-rs  (below): glow tonemap + background composite on [4 x B] tiles
//!
//! env: RES=720|1080 (default 1080), MATH_FRAMES="0,300" (default all), MATH_N=particles
//!      (default 4M), MATH_OUT=path (raw rgb24 stream; a named pipe feeds NVENC),
//!      MATH_PPM=dir (one PPM per listed frame)
#![allow(dead_code, unsafe_op_in_unsafe_fn)]
use cuda_async::device_context::load_module_from_ptx;
use cuda_async::launch::AsyncKernelLaunchBuilder;
use cuda_core::LaunchConfig;
use cutile::api::zeros;
use cutile::error::Error;
use cutile::tensor::{IntoPartition, Tensor, ToHostVec};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

include!("../field.rs");
include!("../poster_layout.rs");
include!("../pngenc.rs");
include!("../pngenc_host.rs");

const SIMT_PTX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/simt/math_gpu_simt.ptx");

#[cutile::module]
mod post {
    use cutile::core::*;

    /// out = clamp(bg + (1 - e^-acc)^0.9, 0, 1), per channel (row 3 is padding).
    #[cutile::entry()]
    fn grade<const B: i32>(
        out: &mut Tensor<f32, { [4, B] }>,
        acc: &Tensor<f32, { [-1, -1] }>,
        bg: &Tensor<f32, { [-1, -1] }>,
    ) {
        let a: Tile<f32, { [4, B] }> = load_tile_like(acc, out);
        let g: Tile<f32, { [4, B] }> = load_tile_like(bg, out);
        let one: Tile<f32, { [4, B] }> = constant(1.0f32, out.shape());
        let zero: Tile<f32, { [4, B] }> = constant(0.0f32, out.shape());
        let glow: Tile<f32, { [4, B] }> = one - exp(a * broadcast_scalar(-1.0f32, out.shape()));
        let pos: Tile<f32, { [4, B] }> = maxf(glow, zero, nan::Disabled, ftz::Disabled);
        let soft: Tile<f32, { [4, B] }> = pow(pos, broadcast_scalar(0.9f32, out.shape()));
        let lo: Tile<f32, { [4, B] }> = maxf(soft + g, zero, nan::Disabled, ftz::Disabled);
        let res: Tile<f32, { [4, B] }> = minf(lo, one, nan::Disabled, ftz::Disabled);
        out.store(res);
    }
}

fn main() -> Result<(), Error> {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio");
    match std::env::var("MATH_MODE").as_deref() {
        Ok("poster") => rt.block_on(run_poster()),
        Ok("pngtest") => rt.block_on(run_pngtest()),
        _ => rt.block_on(run()),
    }
}

/// Pad a device allocation to a multiple of 16 elements. cutile JIT-specializes its fill kernel
/// (behind `zeros`) on the power-of-two divisibility (1..16) of the length, so an odd length
/// would compile a new variant on first use (~150 ms one-off stall in the PNG path). Kernels get
/// explicit element counts, so the padding is never read.
/// (env PAD16_OFF=1 disables it, for A/B timing.)
fn pad16(n: usize) -> usize {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("PAD16_OFF").is_ok()) { n.max(1) } else { n.max(1).next_multiple_of(16) }
}

/// Synthetic test image, RGB8 (bpp 3) or RGBA8 (bpp 4), deterministic. Families from the
/// correctness corpus: solid, noise, checkers, gradients, stripes, repeated pixels, noise/flat
/// bands, sparse dots. The RGBA alpha plane cycles through opaque, fully transparent (with the
/// colour kept: PNG must not touch RGB under alpha 0), a ramp, binary noise and full noise.
fn test_image(pat: usize, w: usize, h: usize, bpp: usize, seed: u32) -> Vec<u8> {
    let mut st = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
    let mut v = vec![0u8; w * h * bpp];
    for y in 0..h { for x in 0..w { for c in 0..bpp {
        let r = rnd();
        v[(y * w + x) * bpp + c] = if c == 3 { match pat % 5 {
            0 => 255,
            1 => 0,
            2 => ((x + 3 * y) & 255) as u8,
            3 => if r & 1 == 0 { 0 } else { 255 },
            _ => (r >> 3) as u8,
        }} else { match pat {
            0 => 0,
            1 => 255,
            2 => r as u8,
            3 => if ((x / 8) + (y / 8)) % 2 == 0 { 230 } else { 20 + c as u8 * 40 },
            4 => (x * 255 / w.max(2).saturating_sub(1).max(1)) as u8,
            5 => (y * 255 / h.max(2).saturating_sub(1).max(1)) as u8,
            6 => ((x + y + c * 7) & 255) as u8,
            7 => if (x / 3) % 2 == 0 { 255 } else { (c * 90) as u8 },
            8 => [[12u8, 200, 7], [99, 99, 99], [0, 255, 128], [3, 1, 4], [250, 9, 77], [5, 5, 5], [128, 64, 32]][x % 7][c],
            9 => if (y / 13) % 2 == 0 { r as u8 } else { 40 },
            _ => if r % 97 == 0 { (r >> 8) as u8 } else { 0 },
        }};
    }}}
    v
}

/// Correctness harness for the GPU PNG encoders (MATH_MODE=pngtest): every corpus image x every
/// encoder config goes through the same kernels as the posters, then is decoded by the png crate
/// and compared byte for byte; files + raw RGB are kept for independent checks (verify_corpus.py).
/// env PNGTEST_QUICK=1: small images only (for compute-sanitizer), POSTER_DIR: output dir.
async fn run_pngtest() -> Result<(), Error> {
    let quick = std::env::var("PNGTEST_QUICK").is_ok();
    let dir = std::env::var("POSTER_DIR").unwrap_or("/content/pngtest".into());
    std::fs::create_dir_all(&dir).unwrap();
    let ptx = std::fs::read_to_string(SIMT_PTX).expect("SIMT PTX missing");
    let module = load_module_from_ptx(&ptx, 0)?;
    let k = |name: &str| module.load_function(name).map(Arc::new);
    let (k_filter, k_deflate, k_coop, k_gather) = (k("png_filter")?, k("png_deflate")?, k("png_deflate_coop")?, k("png_gather")?);
    let (k_rows, k_offs) = (k("png_filter_rows")?, k("png_offsets")?);
    macro_rules! launch {
        ($f:expr, $cfg:expr, [$($buf:expr),*], $args:expr) => {{
            let mut bl = AsyncKernelLaunchBuilder::new($f.clone());
            $( bl.retain_buffer($buf.as_buffer()?.storage().clone(), true); )*
            bl.push_args($args);
            unsafe { bl.finalize_unchecked($cfg) }.await?;
        }};
    }
    let ptr = |t: &Arc<Tensor<f32>>| t.device_pointer().cu_deviceptr();
    let words = |bytes: usize| bytes.div_ceil(4).max(1);
    let to_words = |b: &[u8]| -> Vec<f32> {
        b.chunks(4).map(|q| { let mut x = [0u8; 4]; x[..q.len()].copy_from_slice(q); f32::from_bits(u32::from_le_bytes(x)) }).collect()
    };
    let mut sizes = vec![(1usize, 1usize), (1, 37), (37, 1), (3, 5), (17, 31), (85, 3), (257, 259)];
    if !quick { sizes.extend([(1919, 1079), (4099, 9), (11, 2000), (21845, 2)]); }
    let npat = 11;
    // (name, coop?, chunk, min_run or chain, prime, min_match)
    let cfgs: Vec<(&str, bool, usize, u32, usize, u32)> = vec![
        ("coop60k_r8", true, 61440, 8, 0, 0), ("coop256_r8", true, 256, 8, 0, 0),
        ("coop4k_huff", true, 4096, 0, 0, 0), ("coop1k_r3", true, 1024, 3, 0, 0),
        ("lz8k_c8", false, 8192, 8, 0, 3), ("lz1k_c32_p1k_m6", false, 1024, 32, 1024, 6),
    ];
    // PNGTEST_COOP=1: only the default (block-cooperative) encoder, e.g. for memcheck, which stops at
    // the legacy gpu-lz kernel's known stream-ordered scratch report
    let cfgs: Vec<_> = cfgs.into_iter().filter(|c| c.1 || std::env::var("PNGTEST_COOP").is_err()).collect();
    let (mut n_ok, mut n_bad) = (0usize, 0usize);
    let mut manifest = String::new();
    // PNGTEST_KEEP=1: never drop device buffers (separates our kernels from deferred frees in memcheck)
    let keep_all = std::env::var("PNGTEST_KEEP").is_ok();
    let mut keep: Vec<Arc<Tensor<f32>>> = Vec::new();
    for &bpp in &[3usize, 4] { for &(w, h) in &sizes { for pat in 0..npat {
        let rgb = test_image(pat, w, h, bpp, (w * 31 + h * 17 + pat) as u32);
        let stem = format!("{dir}/p{pat:02}_{w}x{h}_c{bpp}");
        std::fs::write(format!("{stem}.rgb"), &rgb).unwrap();
        let total = h * (bpp * w + 1);
        let bp = bpp as u32;
        let rgb_t: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&Arc::new(to_words(&rgb))).await?.into();
        let raw_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(total))]).await?.into();
        launch!(k_filter, LaunchConfig::for_num_elems(h as u32), [rgb_t, raw_t], (w as u32, h as u32, bp, ptr(&rgb_t), ptr(&raw_t)));
        // block-per-row filters vs the thread-per-row kernel (libpng heuristic) and vs the CPU
        // (cost-aware); raw_t then holds the cost-aware stream that the encoders compress
        let raw2: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(total))]).await?.into();
        let hist_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(256)]).await?.into();
        let rows_cfg = LaunchConfig { grid_dim: (h as u32, 1, 1), block_dim: (PE_COOP as u32, 1, 1), shared_mem_bytes: 0 };
        launch!(k_rows, rows_cfg, [rgb_t, raw2, hist_t], (w as u32, h as u32, bp, ptr(&rgb_t), ptr(&raw2), ptr(&hist_t), 5u32));
        let (r1, r2): (Vec<f32>, Vec<f32>) = ((&raw_t).to_host_vec().await?, (&raw2).to_host_vec().await?);
        if r1.iter().zip(&r2).any(|(a, b)| a.to_bits() != b.to_bits()) { n_bad += 1; eprintln!("[pngtest] FAIL filter mismatch {stem}"); }
        launch!(k_rows, rows_cfg, [rgb_t, raw_t, hist_t], (w as u32, h as u32, bp, ptr(&rgb_t), ptr(&raw_t), ptr(&hist_t), 6u32));
        let r3: Vec<u8> = (&raw_t).to_host_vec().await?.iter().flat_map(|x| x.to_bits().to_le_bytes()).take(total).collect();
        if r3 != pe_filter_image_cost(&rgb, w, h, bpp) { n_bad += 1; eprintln!("[pngtest] FAIL cost filter GPU != CPU {stem}"); }
        if keep_all { keep.push(hist_t.clone()); }
        if keep_all { keep.push(raw2.clone()); }
        if keep_all { keep.push(rgb_t.clone()); keep.push(raw_t.clone()); }
        for &(name, coop, chunk, par, prime, mm) in &cfgs {
            let nch = total.div_ceil(chunk);
            let slot = chunk + PE_SLACK;
            let outs: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(nch * slot))]).await?.into();
            let meta: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(2 * nch)]).await?.into();
            if coop {
                let cfg = LaunchConfig { grid_dim: (nch as u32, 1, 1), block_dim: (PE_COOP as u32, 1, 1), shared_mem_bytes: 0 };
                launch!(k_coop, cfg, [raw_t, outs, meta], (total as u32, chunk as u32, par, bp, ptr(&raw_t), ptr(&outs), ptr(&meta)));
            } else {
                let hb = pe_hash_bits(chunk + prime);
                let scratch: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(nch * ((1usize << hb) + (prime + chunk + 1) / 2 + chunk))]).await?.into();
                launch!(k_deflate, LaunchConfig::for_num_elems(nch as u32), [raw_t, scratch, outs, meta],
                        (nch as u32, total as u32, chunk as u32, par, prime as u32, hb, mm, ptr(&raw_t), ptr(&scratch), ptr(&outs), ptr(&meta)));
                if keep_all { keep.push(scratch.clone()); }
            }
            if keep_all { keep.push(outs.clone()); keep.push(meta.clone()); }
            let offs_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(nch)]).await?.into();
            let res_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(4)]).await?.into();
            let one = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
            launch!(k_offs, one, [meta, offs_t, res_t],
                    (nch as u32, total as u32, chunk as u32, slot as u32, ptr(&meta), ptr(&offs_t), ptr(&res_t)));
            if keep_all { keep.push(offs_t.clone()); keep.push(res_t.clone()); }
            let r: Vec<f32> = (&res_t).to_host_vec().await?;
            let (acc, adler, nbad) = (r[0].to_bits() as usize, r[1].to_bits(), r[2].to_bits());
            // never trust device metadata blindly; cross-check the GPU scan/Adler against the host
            let m: Vec<f32> = (&meta).to_host_vec().await?;
            let mut parts = Vec::new();
            let mut hacc = 0usize;
            for c in 0..nch { hacc += m[2 * c].to_bits() as usize; parts.push((m[2 * c + 1].to_bits(), chunk.min(total - c * chunk))); }
            let sane = nbad == 0 && acc == hacc && acc <= nch * slot && adler == pe_adler_all(&parts);
            let path = format!("{stem}_{name}.png");
            let ok = if !sane { eprintln!("[pngtest] bad metadata: bad {nbad}, total {acc} vs {hacc}"); false } else {
                let dst: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(acc))]).await?.into();
                launch!(k_gather, LaunchConfig::for_num_elems((nch * 32) as u32), [outs, meta, offs_t, dst],
                        (nch as u32, slot as u32, ptr(&outs), ptr(&meta), ptr(&offs_t), ptr(&dst)));
                if keep_all { keep.push(dst.clone()); }
                let d: Vec<f32> = (&dst).to_host_vec().await?;
                let comp: Vec<u8> = d.iter().flat_map(|x| x.to_bits().to_le_bytes()).take(acc).collect();
                pe_write_png(&path, w, h, bpp, &[comp], adler).unwrap();
                // decoder 1: png crate (fdeflate), strict: whole image, byte-exact
                let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&path).unwrap()));
                match dec.read_info() {
                    Ok(mut r) => {
                        let mut buf = vec![0u8; r.output_buffer_size().unwrap_or(0)];
                        match r.next_frame(&mut buf) { Ok(info) => { buf.truncate(info.buffer_size()); buf == rgb } Err(_) => false }
                    }
                    Err(_) => false,
                }
            };
            if ok { n_ok += 1 } else { n_bad += 1; eprintln!("[pngtest] FAIL {path}"); }
            manifest += &format!("{path}\t{stem}.rgb\t{w}\t{h}\t{bpp}\n");
        }
    }}}
    std::fs::write(format!("{dir}/manifest.tsv"), manifest).unwrap();
    eprintln!("[pngtest] png crate decode: {n_ok} identical, {n_bad} failed ({} images x {} encoder configs)",
              2 * sizes.len() * npat, cfgs.len());
    Ok(())
}

/// Poster mode: art + typography for the "Strange Attractors" series, all on the GPU.
/// env: POSTER_IDS="0,1,2,3", POSTER_SCALE (1.0 = A2 @ 300 dpi), POSTER_N (particles),
///      POSTER_ITERS (splat passes), POSTER_BURN, POSTER_DIR (output dir), POSTER_FONTS (font dir),
///      POSTER_PNG = gpu (default: cuda-oxide filter + block-cooperative Huffman/RLE deflate)
///                   | gpu-lz (one thread per chunk, LZ77 hash chains) | cpu (GPU dither, rayon + zlib)
///                   | crate (old: CPU dither + png crate) | all (all four, timed, no overlap),
///      POSTER_CHUNK (gpu, default 61440), POSTER_RUN (gpu: shortest byte run coded as a match,
///      0 = Huffman only, default 8), POSTER_CHUNK_LZ (default 8192), POSTER_CHAIN (gpu-lz hash-chain
///      depth, default 8), POSTER_MINMATCH (gpu-lz, default 3), POSTER_PRIME (gpu-lz, default 0),
///      POSTER_FILTER (gpu: cost = rows re-chosen by estimated code length (default) | sad),
///      POSTER_ALPHA=1 (transparent background: art light -> alpha, text over it; RGBA PNG,
///      `_transparent` file suffix), POSTER_PINNED=0 (download into a pageable Vec instead of the
///      two rotating page-locked buffers)
async fn run_poster() -> Result<(), Error> {
    let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let ids: Vec<usize> = std::env::var("POSTER_IDS").unwrap_or("0,1,2,3".into())
        .split(',').map(|x| x.trim().parse().unwrap()).collect();
    let scale = envf("POSTER_SCALE", 1.0);
    let n = envf("POSTER_N", (8 << 20) as f32) as usize;
    let iters = envf("POSTER_ITERS", 128.0) as usize;
    let burn = envf("POSTER_BURN", 300.0) as usize;
    let dir = std::env::var("POSTER_DIR").unwrap_or("/content/posters".into());
    let fontdir = std::env::var("POSTER_FONTS")
        .unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/fonts").into());
    std::fs::create_dir_all(&dir).unwrap();
    let fonts = load_fonts(&fontdir);
    let (w, h) = ((POSTER_W * scale).round() as usize, (POSTER_H * scale).round() as usize);
    let npx = w * h;
    let stride = npx.div_ceil(1024) * 1024;
    eprintln!("[poster] {w}x{h} ({:.0} dpi on A2), {n} particles x {SUBSTEPS} substeps x {iters} passes",
              300.0 * scale);

    let ptx = std::fs::read_to_string(SIMT_PTX).expect("SIMT PTX missing");
    let module = load_module_from_ptx(&ptx, 0)?;
    let k = |name: &str| module.load_function(name).map(Arc::new);
    let (k_setup, k_init, k_bg, k_step, k_glyph, k_compose) =
        (k("setup_still")?, k("init")?, k("poster_backdrop")?, k("step_panel")?, k("glyph")?, k("compose")?);
    let (k_pack, k_filter, k_deflate, k_gather) = (k("pack_rgb")?, k("png_filter")?, k("png_deflate")?, k("png_gather")?);
    let (k_coop, k_rows, k_offs) = (k("png_deflate_coop")?, k("png_filter_rows")?, k("png_offsets")?);
    let k_pack_rgba = k("pack_rgba")?;
    macro_rules! launch {
        ($f:expr, $threads:expr, [$($buf:expr),*], $args:expr) => {{
            let mut bl = AsyncKernelLaunchBuilder::new($f.clone());
            $( bl.retain_buffer($buf.as_buffer()?.storage().clone(), true); )*
            bl.push_args($args);
            unsafe { bl.finalize_unchecked(LaunchConfig::for_num_elems($threads)) }.await?;
        }};
    }
    // one block of `$block` threads per item
    macro_rules! launch_blocks {
        ($f:expr, $grid:expr, $block:expr, [$($buf:expr),*], $args:expr) => {{
            let mut bl = AsyncKernelLaunchBuilder::new($f.clone());
            $( bl.retain_buffer($buf.as_buffer()?.storage().clone(), true); )*
            bl.push_args($args);
            let cfg = LaunchConfig { grid_dim: ($grid, 1, 1), block_dim: ($block, 1, 1), shared_mem_bytes: 0 };
            unsafe { bl.finalize_unchecked(cfg) }.await?;
        }};
    }
    let ptr = |t: &Arc<Tensor<f32>>| t.device_pointer().cu_deviceptr();
    let prm: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(16384)]).await?.into();
    let pos: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(3 * n)]).await?.into();

    // PNG encoder buffers (u8/u32 data in f32 tensors), allocated once
    let png_mode = std::env::var("POSTER_PNG").unwrap_or("gpu".into());
    let chain = envf("POSTER_CHAIN", 8.0) as u32;
    let min_match = envf("POSTER_MINMATCH", 3.0) as u32;
    let chunk_lz = envf("POSTER_CHUNK_LZ", PE_CHUNK as f32) as usize;
    let chunk_c = envf("POSTER_CHUNK", 61440.0) as usize;
    assert!(chunk_c % 4 == 0 && chunk_c <= 65535 - PE_SLACK, "POSTER_CHUNK: multiple of 4, < 64K");
    let min_run = envf("POSTER_RUN", 8.0) as u32;
    let filter_cost = std::env::var("POSTER_FILTER").as_deref() != Ok("sad");
    let prime = envf("POSTER_PRIME", 0.0) as usize;
    let hb = pe_hash_bits(chunk_lz + prime);
    // POSTER_ALPHA=1: transparent background (art light -> alpha, text over it), RGBA PNG
    let alpha = std::env::var("POSTER_ALPHA").is_ok_and(|v| v != "0");
    let bpp = if alpha { 4usize } else { 3 };
    assert!(!alpha || png_mode != "crate", "POSTER_ALPHA: the crate path is RGB only");
    let total = h * (bpp * w + 1);
    let words = |bytes: usize| bytes.div_ceil(4);
    let use_lz = png_mode == "gpu-lz" || png_mode == "all";
    let use_coop = png_mode == "gpu" || png_mode == "all";
    // (chunk, chunks, slot, per-chunk outputs, per-chunk [size, adler]) of each GPU deflate
    let mut gbuf = std::collections::HashMap::new();
    for (name, ch, on) in [("gpu-lz", chunk_lz, use_lz), ("gpu", chunk_c, use_coop)] {
        if !on { continue; }
        let nch = total.div_ceil(ch);
        let outs: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(nch * (ch + PE_SLACK)))]).await?.into();
        let meta: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(2 * nch)]).await?.into();
        gbuf.insert(name, (ch, nch, ch + PE_SLACK, outs, meta));
    }
    let rgb_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(npx * bpp))]).await?.into();
    let raw_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(total))]).await?.into();
    let nch_lz = total.div_ceil(chunk_lz);
    let scratch: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(if use_lz { nch_lz * ((1usize << hb) + (prime + chunk_lz + 1) / 2 + chunk_lz) } else { 1 })]).await?.into();
    let as_bytes = |v: &[f32], n: usize| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) }.to_vec()
    };
    let mut writers: Vec<std::thread::JoinHandle<String>> = Vec::new();
    // Compressed stream download into page-locked host memory (POSTER_PINNED=0: pageable Vec).
    // Two buffers rotate through a channel: a background writer hands its buffer back when the
    // file is written, so the next poster's download never waits on disk unless both are busy.
    let pinned = std::env::var("POSTER_PINNED").as_deref() != Ok("0") && gbuf.contains_key("gpu") | gbuf.contains_key("gpu-lz");
    let cu_ctx = cuda_async::device_context::with_device(0, |c| c.clone()).expect("CUDA context");
    // Keep freed device memory in the stream-ordered pool instead of returning it to the driver at
    // every synchronisation (release threshold 0 = CUDA's default), so per-poster buffers are
    // re-used without re-mapping. POSTER_POOL_KEEP=0 restores the default.
    if std::env::var("POSTER_POOL_KEEP").as_deref() != Ok("0") {
        cu_ctx.default_mem_pool().expect("default mem pool").set_release_threshold(u64::MAX).expect("release threshold");
    }
    let (pin_tx, pin_rx) = std::sync::mpsc::channel::<cuda_core::PinnedHostBuffer<u8>>();
    if pinned {
        let cap = gbuf.values().map(|g| g.1 * g.2).max().unwrap_or(4);
        for _ in 0..2 { pin_tx.send(cuda_core::PinnedHostBuffer::zeroed(&cu_ctx, cap).expect("pinned host buffer")).unwrap(); }
    }
    eprintln!("[poster] png encoder: {png_mode} (gpu: {} KiB chunks x {PE_COOP} threads, runs >= {min_run}; gpu-lz: {} KiB chunks, prime {} KiB, chain {chain}, min match {min_match})",
              chunk_c / 1024, chunk_lz / 1024, prime / 1024);

    for &i in &ids {
        let t0 = Instant::now();
        let p = poster_spec(i);
        let (px0, py0, pw, ph) = art_panel(&p, w, h);
        let ac = accent(&p);
        let acc: Arc<Tensor<f32>> = zeros::<f32>(&[4, stride]).await?.into();
        let bg: Arc<Tensor<f32>> = zeros::<f32>(&[4, stride]).await?.into();
        let txt: Arc<Tensor<f32>> = zeros::<f32>(&[4, stride]).await?.into();
        let (np, burn, iters, acc_tscale) = art_plan(&p, n, iters, burn);
        let (wu, hu, su, nu) = (w as u32, h as u32, stride as u32, np as u32);

        // ---- art (cuda-oxide): settle particles onto the attractor, then accumulate
        launch!(k_setup, 1, [prm], (p.attr as u32, p.cam.0, p.cam.1, p.cam.2, p.cam.3, p.spread, p.tscale, ptr(&prm)));
        launch!(k_init, nu, [pos], (nu, ptr(&pos)));
        if !alpha { launch!(k_bg, npx as u32, [bg], (wu, hu, su, px0 + pw * 0.5, py0 + ph * 0.5, ac.0, ac.1, ac.2, ptr(&bg))); }
        let wsplat = p.gain * (pw * ph) / (np * SUBSTEPS * iters) as f32;
        for it in 0..burn + iters {
            if it == burn && acc_tscale != p.tscale {
                launch!(k_setup, 1, [prm], (p.attr as u32, p.cam.0, p.cam.1, p.cam.2, p.cam.3, p.spread, acc_tscale, ptr(&prm)));
            }
            let ws = if it >= burn { wsplat } else { 0.0 };
            launch!(k_step, nu, [prm, pos, acc],
                    (it as u32, nu, wu, hu, su, px0, py0, pw as u32, ph as u32, ws, ptr(&prm), ptr(&pos), ptr(&acc)));
        }
        let t1 = Instant::now();

        // ---- grade (cutile): glow tonemap over the poster background
        let out = zeros::<f32>(&[4, stride]).await?;
        let (graded, _, _) = post::grade(out.partition([4, 1024]), acc.clone(), bg.clone()).await?;
        let img: Arc<Tensor<f32>> = graded.unpartition().into();
        drop(acc); drop(bg);
        let t2 = Instant::now();

        // ---- typography: layout on the CPU (rustybuzz), rasterised on the GPU from outlines
        let tech = tech_line(&p, np, iters, acc_tscale, "Rust on an NVIDIA L4 (cuda-oxide + cutile)");
        let lay = build_poster(&fonts, i, w, h, &tech);
        let segs: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&Arc::new(lay.segs.clone())).await?.into();
        for it in &lay.items {
            let (bw, bh) = ((it.bx1 - it.bx0).max(0) as u32, (it.by1 - it.by0).max(0) as u32);
            if bw * bh == 0 { continue; }
            launch!(k_glyph, bw * bh, [txt, segs],
                    (wu, hu, su, ptr(&txt), ptr(&segs), it.seg0, it.nseg, it.ox, it.oy, it.ppu,
                     it.bx0, it.by0, bw, bh, it.col[0], it.col[1], it.col[2], it.col[3]));
        }
        if !alpha { launch!(k_compose, npx as u32, [img, txt], (npx as u32, su, ptr(&img), ptr(&txt))); }
        let t3 = Instant::now();

        // ---- PNG
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        let stem = format!("{dir}/strange_attractors_{:02}_{}{}", i + 1, p.title.to_lowercase(), if alpha { "_transparent" } else { "" });
        let all = png_mode == "all";
        let modes: Vec<&str> = if all && alpha { vec!["cpu", "gpu-lz", "gpu"] }
                               else if all { vec!["crate", "cpu", "gpu-lz", "gpu"] } else { vec![png_mode.as_str()] };
        let mut enc_log = String::new();
        for mode in modes {
            let path = if all { format!("{stem}_{mode}.png") } else { format!("{stem}.png") };
            let te = Instant::now();
            let handle: std::thread::JoinHandle<String> = match mode {
                "crate" => {
                    // old path: download planar f32, dither on one CPU thread, png crate
                    let planar: Vec<f32> = (&img).to_host_vec().await?;
                    let tdl = ms(te, Instant::now());
                    std::thread::spawn(move || {
                        let t = Instant::now();
                        let mut rgb = vec![0u8; npx * 3];
                        for k in 0..npx {
                            for c in 0..3 {
                                let d = (rnd(k as u32, c as u32 + 99) - 0.5) / 255.0;
                                rgb[k * 3 + c] = (clampf(planar[c * stride + k] + d, 0.0, 1.0) * 255.0 + 0.5) as u8;
                            }
                        }
                        let tdi = ms(t, Instant::now());
                        let f = std::fs::File::create(&path).unwrap();
                        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
                        enc.set_color(png::ColorType::Rgb);
                        enc.set_depth(png::BitDepth::Eight);
                        enc.write_header().unwrap().write_image_data(&rgb).unwrap();
                        let size = std::fs::metadata(&path).unwrap().len();
                        format!("crate: download f32 {tdl:.0} ms, dither {tdi:.0} ms, png crate {:.0} ms -> {:.2} MB",
                                ms(t, Instant::now()) - tdi, size as f64 / 1e6)
                    })
                }
                "cpu" => {
                    if alpha { launch!(k_pack_rgba, npx as u32, [img, txt, rgb_t], (npx as u32, su, ptr(&img), ptr(&txt), ptr(&rgb_t))); }
                    else { launch!(k_pack, npx as u32, [img, rgb_t], (npx as u32, su, ptr(&img), ptr(&rgb_t))); }
                    let rgb = as_bytes(&(&rgb_t).to_host_vec().await?, npx * bpp);
                    let tdl = ms(te, Instant::now());
                    std::thread::spawn(move || {
                        let t = Instant::now();
                        let raw = pe_filter_image(&rgb, w, h, bpp);
                        let tf = ms(t, Instant::now());
                        let band = raw.len().div_ceil(rayon::current_num_threads() * 4);
                        let (segs, adler) = pe_deflate_flate2(&raw, band, 6);
                        let tz = ms(t, Instant::now()) - tf;
                        let t2 = Instant::now();
                        let size = pe_write_png(&path, w, h, bpp, &segs, adler).unwrap();
                        format!("cpu: GPU dither + download u8 {tdl:.0} ms, filter {tf:.0} ms, zlib L6 x{} threads {tz:.0} ms, write {:.0} ms -> {:.2} MB",
                                rayon::current_num_threads(), ms(t2, Instant::now()), size as f64 / 1e6)
                    })
                }
                _ => {
                    let (chunk, nch, slot, outs, meta) = gbuf.get(mode).expect("POSTER_PNG: gpu | gpu-lz | cpu | crate | all").clone();
                    if alpha { launch!(k_pack_rgba, npx as u32, [img, txt, rgb_t], (npx as u32, su, ptr(&img), ptr(&txt), ptr(&rgb_t))); }
                    else { launch!(k_pack, npx as u32, [img, rgb_t], (npx as u32, su, ptr(&img), ptr(&rgb_t))); }
                    let ta = Instant::now();
                    if mode == "gpu-lz" {
                        launch!(k_filter, h as u32, [rgb_t, raw_t], (w as u32, h as u32, bpp as u32, ptr(&rgb_t), ptr(&raw_t)));
                    } else {
                        let hist_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(256)]).await?.into();
                        launch_blocks!(k_rows, h as u32, PE_COOP as u32, [rgb_t, raw_t, hist_t],
                                       (w as u32, h as u32, bpp as u32, ptr(&rgb_t), ptr(&raw_t), ptr(&hist_t), 5u32));
                        if filter_cost {
                            launch_blocks!(k_rows, h as u32, PE_COOP as u32, [rgb_t, raw_t, hist_t],
                                           (w as u32, h as u32, bpp as u32, ptr(&rgb_t), ptr(&raw_t), ptr(&hist_t), 6u32));
                        }
                    }
                    let tb = Instant::now();
                    if mode == "gpu-lz" {
                        launch!(k_deflate, nch as u32, [raw_t, scratch, outs, meta],
                                (nch as u32, total as u32, chunk as u32, chain, prime as u32, hb, min_match,
                                 ptr(&raw_t), ptr(&scratch), ptr(&outs), ptr(&meta)));
                    } else {
                        launch_blocks!(k_coop, nch as u32, PE_COOP as u32, [raw_t, outs, meta],
                                       (total as u32, chunk as u32, min_run, bpp as u32, ptr(&raw_t), ptr(&outs), ptr(&meta)));
                    }
                    let tc = Instant::now();
                    // sizes -> offsets + Adler-32 on the GPU; the host reads 3 words
                    let offs_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(nch)]).await?.into();
                    let res_t: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(4)]).await?.into();
                    launch_blocks!(k_offs, 1, 1024, [meta, offs_t, res_t],
                                   (nch as u32, total as u32, chunk as u32, slot as u32, ptr(&meta), ptr(&offs_t), ptr(&res_t)));
                    let r: Vec<f32> = (&res_t).to_host_vec().await?;
                    let (acc_off, adler, bad) = (r[0].to_bits() as usize, r[1].to_bits(), r[2].to_bits());
                    assert!(bad == 0 && acc_off <= nch * slot, "GPU deflate metadata out of bounds ({bad} chunks)");
                    let tm = Instant::now();
                    let to = tm;
                    let dst: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(words(acc_off).max(1))]).await?.into();
                    let tz = Instant::now();
                    launch!(k_gather, (nch * 32) as u32, [outs, meta, offs_t, dst],
                            (nch as u32, slot as u32, ptr(&outs), ptr(&meta), ptr(&offs_t), ptr(&dst)));
                    let tg = Instant::now();
                    // the gather future has completed, so a synchronous copy sees its output
                    let (comp, pin) = if pinned {
                        let mut pb = pin_rx.recv().expect("pinned buffer");
                        assert!(acc_off <= pb.len());
                        cu_ctx.bind_to_thread().expect("bind context");
                        let rc = unsafe { cuda_core::sys::cuMemcpyDtoH_v2(pb.as_mut_ptr() as *mut _, dst.device_pointer().cu_deviceptr(), acc_off) };
                        assert!(rc == cuda_core::sys::cudaError_enum_CUDA_SUCCESS, "cuMemcpyDtoH: {rc:?}");
                        (Vec::new(), Some(pb))
                    } else { (as_bytes(&(&dst).to_host_vec().await?, acc_off), None) };
                    let pin_back = pin_tx.clone();
                    let td = Instant::now();
                    let (tpack, tfil, tdef, tgat) = (ms(te, ta), ms(ta, tb), ms(tb, tc), ms(tc, td));
                    let mname = mode.to_string();
                    let _ = to;
                    let sub = format!("[offsets+adler {:.1}, alloc {:.1}, gather {:.1}, dl{} {:.1}]",
                                      ms(tc, tm), ms(tm, tz), ms(tz, tg), if pinned { " pinned" } else { "" }, ms(tg, td));
                    std::thread::spawn(move || {
                        let t = Instant::now();
                        let size = match &pin {
                            Some(pb) => pe_write_png(&path, w, h, bpp, &[&pb.as_slice()[..acc_off]], adler),
                            None => pe_write_png(&path, w, h, bpp, &[&comp[..]], adler),
                        }.unwrap();
                        if let Some(pb) = pin { let _ = pin_back.send(pb); }
                        format!("{mname}: dither {tpack:.1} ms, filter {tfil:.1} ms, deflate {tdef:.1} ms, sizes+gather+download {tgat:.1} ms {sub}, crc+write {:.0} ms -> {:.2} MB",
                                ms(t, Instant::now()), size as f64 / 1e6)
                    })
                }
            };
            if all {
                let r = handle.join().unwrap();
                enc_log += &format!("\n[poster]   {r}  (total {:.0} ms)", ms(te, Instant::now()));
            } else {
                writers.push(handle);
            }
        }
        let t4 = Instant::now();
        eprintln!("[poster] {} particles, burn {burn} + {iters} passes", group3(np));
        eprintln!("[poster] {stem}: art {:.0} ms | grade {:.0} ms | text {} outlines {:.0} ms | png (blocking part) {:.0} ms{enc_log}",
                  ms(t0, t1), ms(t1, t2), lay.items.len(), ms(t2, t3), ms(t3, t4));
    }
    for wtr in writers { eprintln!("[poster]   {}", wtr.join().unwrap()); }
    Ok(())
}

async fn run() -> Result<(), Error> {
    let (w, h) = match std::env::var("RES").as_deref() { Ok("720") => (1280, 720), _ => (1920, 1080) };
    let npx = w * h;
    let mut b = 1024;
    while npx % b != 0 { b /= 2; }
    let n: usize = std::env::var("MATH_N").ok().and_then(|s| s.parse().ok()).unwrap_or(4 << 20);
    let only: Option<Vec<usize>> = std::env::var("MATH_FRAMES").ok()
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect());
    let last = only.as_ref().map(|v| *v.iter().max().unwrap()).unwrap_or(NFRAMES - 1);
    let wsplat = GAIN * npx as f32 / (n * SUBSTEPS) as f32;
    eprintln!("[math_gpu] {w}x{h}, {n} particles x {SUBSTEPS} substeps, frames 0..={last}, tile [4 x {b}]");

    let ptx = std::fs::read_to_string(SIMT_PTX).expect("SIMT PTX missing: build with `cargo oxide run math_gpu`");
    let module = load_module_from_ptx(&ptx, 0)?;
    let k_setup = Arc::new(module.load_function("setup")?);
    let k_init = Arc::new(module.load_function("init")?);
    let k_backdrop = Arc::new(module.load_function("backdrop")?);
    let k_fade = Arc::new(module.load_function("fade")?);
    let k_step = Arc::new(module.load_function("step")?);

    let prm: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(16384)]).await?.into();
    let pos: Arc<Tensor<f32>> = zeros::<f32>(&[pad16(3 * n)]).await?.into();

    let acc: Arc<Tensor<f32>> = zeros::<f32>(&[4, npx]).await?.into();
    let bg: Arc<Tensor<f32>> = zeros::<f32>(&[4, npx]).await?.into();
    let ptr = |t: &Arc<Tensor<f32>>| t.device_pointer().cu_deviceptr();
    let (wu, hu, nu) = (w as u32, h as u32, n as u32);

    // SAFETY (all launches): kernels bounds-check their thread index; `step` writes only
    // its own particle and touches the glow buffer through atomics only.
    macro_rules! launch {
        ($f:expr, $threads:expr, [$($buf:expr),*], $args:expr) => {{
            let mut bl = AsyncKernelLaunchBuilder::new($f.clone());
            $( bl.retain_buffer($buf.as_buffer()?.storage().clone(), true); )*
            bl.push_args($args);
            unsafe { bl.finalize_unchecked(LaunchConfig::for_num_elems($threads)) }.await?;
        }};
    }
    launch!(k_init, nu, [pos], (nu, ptr(&pos)));
    launch!(k_backdrop, npx as u32, [bg], (wu, hu, ptr(&bg)));

    let mut raw_out = std::env::var("MATH_OUT").ok().map(|p| std::fs::File::create(p).unwrap());
    let ppm_dir = std::env::var("MATH_PPM").ok();
    let t_all = Instant::now();
    let (mut t_sim, mut t_post, mut t_io) = (0f64, 0f64, 0f64);
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;

    for fi in 0..=last {
        let t0 = Instant::now();
        launch!(k_setup, 1, [prm], (fi as u32, ptr(&prm)));
        launch!(k_fade, (4 * npx) as u32, [acc], ((4 * npx) as u32, ptr(&acc)));
        launch!(k_step, nu, [prm, pos, acc], (fi as u32, nu, wu, hu, wsplat, ptr(&prm), ptr(&pos), ptr(&acc)));
        let t1 = Instant::now();
        let wanted = only.as_ref().map(|v| v.contains(&fi)).unwrap_or(true);
        if !wanted { t_sim += ms(t0, t1); continue; }

        let out = zeros::<f32>(&[4, npx]).await?;
        let (graded, _, _) = post::grade(out.partition([4, b]), acc.clone(), bg.clone()).await?;
        let planar: Vec<f32> = graded.unpartition().to_host_vec().await?;
        let t2 = Instant::now();
        let mut rgb = vec![0u8; npx * 3];
        for i in 0..npx {
            for ch in 0..3 { rgb[i * 3 + ch] = (planar[ch * npx + i] * 255.0 + 0.5) as u8; }
        }
        if let Some(f) = raw_out.as_mut() { f.write_all(&rgb).unwrap(); }
        if let Some(d) = &ppm_dir {
            let mut f = std::fs::File::create(format!("{d}/m{fi:04}.ppm")).unwrap();
            write!(f, "P6\n{w} {h}\n255\n").unwrap();
            f.write_all(&rgb).unwrap();
        }
        let t3 = Instant::now();
        if fi > 0 { t_sim += ms(t0, t1); t_post += ms(t1, t2); t_io += ms(t2, t3); }
        if fi % 150 == 0 || only.is_some() {
            eprintln!("[math_gpu] frame {fi:4} (t={:5.1}s): sim {:6.1} ms | Tile grade+copy {:6.1} ms | pack+write {:5.1} ms",
                      fi as f32 / FPS, ms(t0, t1), ms(t1, t2), ms(t2, t3));
        }
    }
    let m = last.max(1) as f64;
    eprintln!("[math_gpu] mean/frame: sim {:.1} ms, grade+copy {:.1} ms, pack+write {:.1} ms",
              t_sim / m, t_post / m, t_io / m);
    eprintln!("[math_gpu] total {:.2}s for {} frames", t_all.elapsed().as_secs_f64(), last + 1);
    Ok(())
}

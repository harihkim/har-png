//! Compare PNG encoders on an existing RGB8 PNG; every output is decoded and checked.
//! usage: pngbench in.png outdir [chunk]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]
include!("../../../pngenc.rs");
include!("../../../pngenc_host.rs");
use std::time::Instant;

fn decode(path: &str) -> (Vec<u8>, usize, usize) {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgb);
    buf.truncate(info.buffer_size());
    (buf, info.width as usize, info.height as usize)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (rgb, w, h) = decode(&a[1]);
    let dir = &a[2];
    let chunk: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(PE_CHUNK);
    let raw_mb = (h * (3 * w + 1)) as f64 / 1e6;
    eprintln!("{w}x{h}, raw stream {raw_mb:.1} MB, {} threads", rayon::current_num_threads());
    let check = |name: &str, path: &str, ms: f64, size: usize| {
        let (back, _, _) = decode(path);
        let ok = back == rgb;
        eprintln!("{name:<34} {ms:8.0} ms  {:7.2} MB  ({:4.1}%)  pixels {}", size as f64 / 1e6,
                  100.0 * size as f64 / (raw_mb * 1e6), if ok { "identical" } else { "MISMATCH" });
        assert!(ok);
    };

    let quick = std::env::var("QUICK").is_ok();
    // 1. png crate, default settings (what the poster renderer used)
    let t = Instant::now();
    if !quick {
    let p = format!("{dir}/enc_pngcrate.png");
    {
        let f = std::io::BufWriter::new(std::fs::File::create(&p).unwrap());
        let mut e = png::Encoder::new(f, w as u32, h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(&rgb).unwrap();
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    check("png crate (1 thread, default)", &p, ms, std::fs::metadata(&p).unwrap().len() as usize);
    }

    // 1b. png crate fast modes (fdeflate), one thread, as the supplement's CPU baselines
    for (name, comp) in [("Fastest", png::Compression::Fastest), ("Fast", png::Compression::Fast)] {
        let t = Instant::now();
        let p = format!("{dir}/enc_png_{name}.png");
        {
            let f = std::io::BufWriter::new(std::fs::File::create(&p).unwrap());
            let mut e = png::Encoder::new(f, w as u32, h as u32);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Eight);
            e.set_compression(comp);
            e.write_header().unwrap().write_image_data(&rgb).unwrap();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        check(&format!("png crate {name} (fdeflate, 1 thr)"), &p, ms, std::fs::metadata(&p).unwrap().len() as usize);
    }

    // 2. filtering alone
    let t = Instant::now();
    let raw = pe_filter_image(&rgb, w, h, 3);
    let fms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{:<34} {fms:8.0} ms", "  filter rows (rayon)");

    // 3. flate2 bands, sync-flushed
    let band = raw.len().div_ceil(rayon::current_num_threads() * 4);
    for level in if quick { vec![6u32] } else { vec![1u32, 6] } {
        let t = Instant::now();
        let raw = pe_filter_image(&rgb, w, h, 3);
        let (segs, adler) = pe_deflate_flate2(&raw, band, level);
        let p = format!("{dir}/enc_flate2_l{level}.png");
        let size = pe_write_png(&p, w, h, 3, &segs, adler).unwrap();
        check(&format!("filter + flate2 L{level} bands (rayon)"), &p, t.elapsed().as_secs_f64() * 1e3, size);
    }

    // 3b. supplement experiments: row-filter policy (exact sizes with our encoder, 60K, runs >= 8),
    //     and one global codebook vs per-section tables (order-0 entropy, a lower bound)
    if std::env::var("FILTERS").is_ok() {
        let sad = pe_filter_image(&rgb, w, h, 3);
        let mut cost = pe_cost_table(&sad, 3 * w);
        let names = ["None", "Sub", "Up", "Average", "Paeth", "min |residual| (libpng)", "min est. bits"];
        for mode in [0u32, 1, 2, 3, 4, 5, 6, 7] {
            let t = Instant::now();
            let raw = if mode == 7 {
                // iterate the cost model once more on its own output
                let r6 = pe_filter_image_mode(&rgb, w, h, 3, 6, &cost);
                cost = pe_cost_table(&r6, 3 * w);
                pe_filter_image_mode(&rgb, w, h, 3, 6, &cost)
            } else { pe_filter_image_mode(&rgb, w, h, 3, mode, &cost) };
            let tf = t.elapsed().as_secs_f64() * 1e3;
            let (segs, adler) = pe_deflate_cpu(&raw, 61440, 0, 0, 8, 3);
            let p = format!("{dir}/enc_filter{mode}.png");
            let size = pe_write_png(&p, w, h, 3, &segs, adler).unwrap();
            let name = if mode == 7 { "min est. bits, 2 iterations" } else { names[mode as usize] };
            check(&format!("filter: {name} ({tf:.0} ms)"), &p, t.elapsed().as_secs_f64() * 1e3, size);
            if mode == 5 {
                let per: f64 = raw.chunks(61440).map(entropy_bytes).sum();
                eprintln!("  entropy bound: per-60K-section tables {:.2} MB, one global table {:.2} MB",
                          per / 1e6, entropy_bytes(&raw) / 1e6);
            }
        }
        return;
    }

    // 4. our chunk encoder (same code as the GPU kernel)
    let prime: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(0);
    // configs "chain:min_match,..." (chain 0 = Huffman only; min_match 6 = zlib Z_FILTERED)
    let cfgs = std::env::var("CFG").unwrap_or("0:3,8:3,8:6,32:6,128:6".into());
    for cfg in cfgs.split(',') {
        let mut it = cfg.split(':');
        let chain: u32 = it.next().unwrap().parse().unwrap();
        let mm: usize = it.next().unwrap_or("3").parse().unwrap();
        let t = Instant::now();
        let raw = pe_filter_image(&rgb, w, h, 3);
        let (segs, adler) = pe_deflate_cpu(&raw, chunk, chain, prime, mm, 3);
        let p = format!("{dir}/enc_ours_cpu.png");
        let size = pe_write_png(&p, w, h, 3, &segs, adler).unwrap();
        check(&format!("ours {}K+{}K, chain {chain} min {mm}", chunk / 1024, prime / 1024), &p,
              t.elapsed().as_secs_f64() * 1e3, size);
    }
}

/// Order-0 entropy bytes of a byte slice.
fn entropy_bytes(b: &[u8]) -> f64 {
    let mut h = [0u64; 256];
    for &v in b { h[v as usize] += 1; }
    let n = b.len() as f64;
    h.iter().filter(|&&c| c > 0).map(|&c| -(c as f64) * (c as f64 / n).log2()).sum::<f64>() / 8.0
}

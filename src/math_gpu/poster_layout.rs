// Poster layout for the "Strange Attractors" series — CPU side, pure Rust.
// Text is shaped with rustybuzz (HarfBuzz port: kerning, ligatures), glyph outlines are
// read from the font as Bézier curves and flattened into line segments sized for the
// output resolution. The GPU (or the CPU preview) then rasterises every glyph and rule
// with `outline_coverage` from field.rs. Include after field.rs; needs the `rustybuzz` crate.
use std::collections::HashMap;

/// Full-resolution canvas: A2 portrait (420 x 594 mm) at 300 dpi.
const POSTER_W: f32 = 4961.0;
const POSTER_H: f32 = 7016.0;
/// Art panel (full-res y range); the attractor is projected into this band.
const ART_Y0: f32 = 430.0;
const ART_Y1: f32 = 5150.0;

/// One thing to rasterise: a glyph (or rule) outline placed on the canvas.
struct Item { seg0: u32, nseg: u32, ox: f32, oy: f32, ppu: f32, bx0: i32, by0: i32, bx1: i32, by1: i32, col: [f32; 4] }

struct PosterSpec {
    attr: usize, title: &'static str, eqs: [&'static str; 3], params: &'static str, desc: &'static str,
    cam: (f32, f32, f32, f32), spread: f32, gain: f32, shift_x: f32,
    /// step multiplier and burn-in length in the attractor's own time units
    tscale: f32, settle: f32,
    /// 0 = density render (many particles, short paths). Otherwise draw this many orbits,
    /// each traced for `orbit_time` native units with a finer step (`orbit_tscale`).
    /// Lorenz needs it: its invariant density is smooth, the structure is in the orbits.
    orbits: usize, orbit_time: f32, orbit_tscale: f32,
}

fn poster_spec(i: usize) -> PosterSpec {
    match i {
        0 => PosterSpec { attr: 0, title: "Lorenz",
            eqs: ["dx/dt = σ(y − x)", "dy/dt = x(ρ − z) − y", "dz/dt = xy − βz"],
            params: "σ = 10    ρ = 28    β = 8/3",
            desc: "Edward Lorenz, 1963. Three equations from a toy model of atmospheric convection, and the first portrait of deterministic chaos: two wings, and an orbit that never decides between them.",
            cam: (1.62, 0.12, 3.4, 2.35), spread: 0.18, gain: 0.14, shift_x: 0.04,
            tscale: 4.0, settle: 40.0, orbits: 1024, orbit_time: 1.1, orbit_tscale: 0.1 },
        1 => PosterSpec { attr: 1, title: "Aizawa",
            eqs: ["dx/dt = (z − b)x − dy", "dy/dt = dx + (z − b)y", "dz/dt = c + az − z³/3 − (x² + y²)(1 + ez) + fzx³"],
            params: "a = 0.95   b = 0.7   c = 0.6   d = 3.5   e = 0.25   f = 0.1",
            desc: "A sphere pierced by a tube. Orbits spiral over the surface, dive down the central axis and climb back out, never retracing the same path twice.",
            cam: (3.8, 0.38, 3.4, 2.4), spread: 0.18, gain: 0.10, shift_x: 0.0,
            tscale: 4.0, settle: 60.0, orbits: 0, orbit_time: 0.0, orbit_tscale: 0.0 },
        2 => PosterSpec { attr: 2, title: "Thomas",
            eqs: ["dx/dt = sin y − bx", "dy/dt = sin z − by", "dz/dt = sin x − bz"],
            params: "b = 0.208186",
            desc: "René Thomas’ cyclically symmetric system: rotate x → y → z → x and the equations do not change. A little friction, b, and three sines are enough for chaos.",
            cam: (6.04, 0.40, 3.7, 2.35), spread: 0.18, gain: 0.06, shift_x: 0.0,
            tscale: 1.0, settle: 60.0, orbits: 0, orbit_time: 0.0, orbit_tscale: 0.0 },
        _ => PosterSpec { attr: 3, title: "Halvorsen",
            eqs: ["dx/dt = −ax − 4y − 4z − y²", "dy/dt = −ay − 4z − 4x − z²", "dz/dt = −az − 4x − 4y − x²"],
            params: "a = 1.4",
            desc: "Cyclically symmetric like Thomas, but quadratic: three interlocking wings wound around the diagonal x = y = z, each one feeding the next.",
            cam: (8.28, 0.18, 3.5, 2.8), spread: 0.18, gain: 0.09, shift_x: -0.085,
            tscale: 4.0, settle: 40.0, orbits: 0, orbit_time: 0.0, orbit_tscale: 0.0 },
    }
}

/// Font slots used by the layout.
const F_TITLE: usize = 0;   // Inter Display ExtraLight
const F_LIGHT: usize = 1;   // Inter Light
const F_REG: usize = 2;     // Inter Regular
const F_MED: usize = 3;     // Inter Medium
const F_MONO: usize = 4;    // JetBrains Mono Light
const FONT_FILES: [&str; 5] = ["InterDisplay-ExtraLight.otf", "Inter-Light.otf", "Inter-Regular.otf",
                               "Inter-Medium.otf", "JetBrainsMono-Light.ttf"];

fn load_fonts(dir: &str) -> Vec<rustybuzz::Face<'static>> {
    FONT_FILES.iter().map(|f| {
        let data: &'static [u8] = Box::leak(std::fs::read(format!("{dir}/{f}"))
            .unwrap_or_else(|e| panic!("font {dir}/{f}: {e}")).into_boxed_slice());
        rustybuzz::Face::from_slice(data, 0).expect("bad font")
    }).collect()
}

/// Flattens a glyph outline (lines, quadratic and cubic Béziers) into closed line segments.
struct Flatten<'a> { segs: &'a mut Vec<f32>, start: (f32, f32), cur: (f32, f32), ppu: f32 }
impl Flatten<'_> {
    fn seg(&mut self, x: f32, y: f32) {
        if (x, y) != self.cur { self.segs.extend_from_slice(&[self.cur.0, self.cur.1, x, y]); }
        self.cur = (x, y);
    }
    /// subdivisions from the control polygon length in pixels (~4 px chords)
    fn steps(&self, pts: &[(f32, f32)]) -> usize {
        let mut len = 0.0;
        for w in pts.windows(2) { len += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt(); }
        ((len * self.ppu / 4.0).ceil() as usize).clamp(2, 64)
    }
}
impl rustybuzz::ttf_parser::OutlineBuilder for Flatten<'_> {
    fn move_to(&mut self, x: f32, y: f32) { self.start = (x, y); self.cur = (x, y); }
    fn line_to(&mut self, x: f32, y: f32) { self.seg(x, y); }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.cur;
        let n = self.steps(&[p0, (x1, y1), (x, y)]);
        for k in 1..=n {
            let t = k as f32 / n as f32; let u = 1.0 - t;
            self.seg(u * u * p0.0 + 2.0 * u * t * x1 + t * t * x, u * u * p0.1 + 2.0 * u * t * y1 + t * t * y);
        }
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.cur;
        let n = self.steps(&[p0, (x1, y1), (x2, y2), (x, y)]);
        for k in 1..=n {
            let t = k as f32 / n as f32; let u = 1.0 - t;
            let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            self.seg(a * p0.0 + b * x1 + c * x2 + d * x, a * p0.1 + b * y1 + c * y2 + d * y);
        }
    }
    fn close(&mut self) { let s = self.start; self.seg(s.0, s.1); }
}

/// Builds the list of outlines for one poster at a given canvas size.
struct Layout<'f> {
    fonts: &'f [rustybuzz::Face<'static>], s: f32, w: usize, h: usize,
    segs: Vec<f32>, items: Vec<Item>, cache: HashMap<(usize, u16, u32), (u32, u32)>,
}

impl<'f> Layout<'f> {
    fn new(fonts: &'f [rustybuzz::Face<'static>], w: usize, h: usize) -> Self {
        Layout { fonts, s: w as f32 / POSTER_W, w, h, segs: Vec::new(), items: Vec::new(), cache: HashMap::new() }
    }

    fn shape(&self, f: usize, s: &str) -> Vec<(u16, f32, f32, f32)> {
        let mut b = rustybuzz::UnicodeBuffer::new();
        b.push_str(s);
        let g = rustybuzz::shape(&self.fonts[f], &[], b);
        g.glyph_infos().iter().zip(g.glyph_positions())
            .map(|(i, p)| (i.glyph_id as u16, p.x_advance as f32, p.x_offset as f32, p.y_offset as f32)).collect()
    }

    /// Width in full-resolution pixels.
    fn measure(&self, f: usize, s: &str, size: f32, track: f32) -> f32 {
        let upm = self.fonts[f].units_per_em() as f32;
        let g = self.shape(f, s);
        let adv: f32 = g.iter().map(|x| x.1).sum::<f32>() * size / upm;
        adv + track * size * (g.len().max(1) - 1) as f32
    }

    /// Places a line of text; x/baseline/size in full-res px; align 0 = left, 0.5 = centre, 1 = right.
    fn text(&mut self, f: usize, s: &str, size: f32, x: f32, base: f32, track: f32, col: [f32; 4], align: f32) {
        let width = self.measure(f, s, size, track);
        let (sc, upm) = (self.s, self.fonts[f].units_per_em() as f32);
        let ppu = size * sc / upm;
        let mut pen = (x - align * width) * sc;
        let base = base * sc;
        for (gid, adv, xo, yo) in self.shape(f, s) {
            let face = &self.fonts[f];
            let gl = rustybuzz::ttf_parser::GlyphId(gid);
            if let Some(bb) = face.glyph_bounding_box(gl) {
                let key = (f, gid, ppu.to_bits());
                let (seg0, nseg) = match self.cache.get(&key) {
                    Some(&v) => v,
                    None => {
                        let seg0 = (self.segs.len() / 4) as u32;
                        let mut fl = Flatten { segs: &mut self.segs, start: (0.0, 0.0), cur: (0.0, 0.0), ppu };
                        face.outline_glyph(gl, &mut fl);
                        let v = (seg0, (self.segs.len() / 4) as u32 - seg0);
                        self.cache.insert(key, v);
                        v
                    }
                };
                let (ox, oy) = (pen + xo * ppu, base - yo * ppu);
                self.items.push(Item { seg0, nseg, ox, oy, ppu,
                    bx0: (ox + bb.x_min as f32 * ppu).floor() as i32 - 2, by0: (oy - bb.y_max as f32 * ppu).floor() as i32 - 2,
                    bx1: (ox + bb.x_max as f32 * ppu).ceil() as i32 + 2, by1: (oy - bb.y_min as f32 * ppu).ceil() as i32 + 2,
                    col });
            }
            pen += adv * ppu + track * size * sc;
        }
    }

    /// Filled rectangle (full-res px), e.g. hairline rules.
    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]) {
        let sc = self.s;
        let (x0, y0, x1, y1) = (x0 * sc, y0 * sc, x1 * sc, y1 * sc);
        let seg0 = (self.segs.len() / 4) as u32;
        // pixel units, y up (= -y down), so ppu = 1 and the origin is the canvas origin
        for &(a, b, c, d) in &[(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)] {
            self.segs.extend_from_slice(&[a, -b, c, -d]);
        }
        self.items.push(Item { seg0, nseg: 4, ox: 0.0, oy: 0.0, ppu: 1.0,
            bx0: x0.floor() as i32 - 2, by0: y0.floor() as i32 - 2, bx1: x1.ceil() as i32 + 2, by1: y1.ceil() as i32 + 2, col });
    }

    /// Greedy word wrap to a width in full-res px.
    fn wrap(&self, f: usize, s: &str, size: f32, track: f32, maxw: f32) -> Vec<String> {
        let mut lines: Vec<String> = Vec::new();
        let mut cur = String::new();
        for word in s.split(' ').filter(|w| !w.is_empty()) { // only ASCII spaces break (NBSP glues)
            let cand = if cur.is_empty() { word.to_string() } else { format!("{cur} {word}") };
            if self.measure(f, &cand, size, track) > maxw && !cur.is_empty() {
                lines.push(std::mem::replace(&mut cur, word.to_string()));
            } else {
                cur = cand;
            }
        }
        if !cur.is_empty() { lines.push(cur); }
        lines
    }
}

fn accent(p: &PosterSpec) -> V { palette(HUE[p.attr] + p.spread * 0.6) }

/// The whole typographic layout of poster `i` (0..4).
fn build_poster<'f>(fonts: &'f [rustybuzz::Face<'static>], i: usize, w: usize, h: usize, tech: &str) -> Layout<'f> {
    let p = poster_spec(i);
    let mut l = Layout::new(fonts, w, h);
    let (m, wf) = (330.0, POSTER_W);
    let white = |a: f32| [1.0, 1.0, 1.0, a];
    let ac = accent(&p);
    let acc = [ac.0 * 0.5 + 0.5, ac.1 * 0.5 + 0.5, ac.2 * 0.5 + 0.5, 0.95];

    // header
    l.text(F_MED, "STRANGE ATTRACTORS", 62.0, m, 300.0, 0.22, white(0.80), 0.0);
    l.text(F_MED, &format!("N° 0{} / 04", i + 1), 62.0, wf - m, 300.0, 0.16, acc, 1.0);
    l.rect(m, 372.0, wf - m, 375.0, white(0.22));

    // title + two columns
    l.text(F_TITLE, p.title, 560.0, m - 22.0, 5700.0, -0.01, white(0.96), 0.0);
    let col2 = wf * 0.5 + 80.0;
    for (k, e) in p.eqs.iter().enumerate() {
        // long equations (Aizawa) step down a size so they fit the column
        let mut size = 78.0;
        while l.measure(F_MONO, e, size, 0.0) > col2 - 120.0 - m && size > 40.0 { size -= 2.0; }
        l.text(F_MONO, e, size, m, 5960.0 + 130.0 * k as f32, 0.0, white(0.86), 0.0);
    }
    l.text(F_REG, p.params, 64.0, m, 6400.0, 0.02, acc, 0.0);
    for (k, line) in l.wrap(F_LIGHT, p.desc, 78.0, 0.0, wf - m - col2).iter().enumerate() {
        l.text(F_LIGHT, line, 78.0, col2, 5960.0 + 112.0 * k as f32, 0.0, white(0.78), 0.0);
    }

    // footer
    l.rect(m, 6560.0, wf - m, 6563.0, white(0.22));
    l.text(F_REG, tech, 50.0, m, 6700.0, 0.02, white(0.50), 0.0);
    l.text(F_MED, "made of math", 50.0, wf - m, 6700.0, 0.12, white(0.70), 1.0);
    l
}

/// Art panel in canvas pixels: (x0, y0, width, height); the attractor is centred in it.
fn art_panel(p: &PosterSpec, w: usize, h: usize) -> (f32, f32, f32, f32) {
    let s = w as f32 / POSTER_W;
    let _ = h;
    (p.shift_x * w as f32, ART_Y0 * s, w as f32, (ART_Y1 - ART_Y0) * s)
}

/// Burn-in passes needed to integrate `settle` native time units (at least `min`).
fn burn_passes(p: &PosterSpec, min: usize) -> usize {
    let per_pass = SPEED[p.attr] * p.tscale / FPS; // SUBSTEPS * dt * SPEED
    min.max((p.settle / per_pass).ceil() as usize)
}

/// How the art is integrated: (particles, burn passes, splat passes, splat-phase tscale).
fn art_plan(p: &PosterSpec, n: usize, iters: usize, burn_min: usize) -> (usize, usize, usize, f32) {
    let burn = burn_passes(p, burn_min);
    if p.orbits == 0 { return (n, burn, iters, p.tscale); }
    let per_pass = SPEED[p.attr] * p.orbit_tscale / FPS;
    (p.orbits, burn, (p.orbit_time / per_pass).ceil() as usize, p.orbit_tscale)
}

/// Footer line describing the render.
fn tech_line(p: &PosterSpec, n: usize, iters: usize, acc_tscale: f32, machine: &str) -> String {
    let h = SPEED[p.attr] * acc_tscale / FPS / SUBSTEPS as f32;
    let samples = (n * SUBSTEPS * iters) as f64;
    let what = if p.orbits > 0 {
        format!("{} orbits · {:.1} million samples", group3(n), samples / 1e6)
    } else {
        format!("{} particles · {:.1} billion samples", group3(n), samples / 1e9)
    };
    format!("{what} · RK2, h = {h:.2e} · {machine}")
}

fn group3(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (k, c) in s.chars().enumerate() {
        if k > 0 && (s.len() - k) % 3 == 0 { out.push(','); }
        out.push(c);
    }
    out
}

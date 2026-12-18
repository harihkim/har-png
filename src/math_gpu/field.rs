// Shared math for the attractor film: compiled for the CPU (preview + audio) and,
// unchanged, for the GPU by cuda-oxide (simt/). Pure f32 math, no allocation.
use std::f32::consts::PI;
use std::ops::{Add, Mul, Neg, Sub};

// ---------------------------------------------------------------- vectors
#[derive(Clone, Copy, Debug, Default)]
struct V(f32, f32, f32);
const fn v(x: f32, y: f32, z: f32) -> V { V(x, y, z) }
impl Add for V { type Output = V; fn add(self, o: V) -> V { v(self.0 + o.0, self.1 + o.1, self.2 + o.2) } }
impl Sub for V { type Output = V; fn sub(self, o: V) -> V { v(self.0 - o.0, self.1 - o.1, self.2 - o.2) } }
impl Mul<f32> for V { type Output = V; fn mul(self, s: f32) -> V { v(self.0 * s, self.1 * s, self.2 * s) } }
impl Neg for V { type Output = V; fn neg(self) -> V { v(-self.0, -self.1, -self.2) } }
impl V {
    fn dot(self, o: V) -> f32 { self.0 * o.0 + self.1 * o.1 + self.2 * o.2 }
    fn len(self) -> f32 { self.dot(self).sqrt() }
    fn norm(self) -> V { self * (1.0 / self.len()) }
    fn cross(self, o: V) -> V { v(self.1 * o.2 - self.2 * o.1, self.2 * o.0 - self.0 * o.2, self.0 * o.1 - self.1 * o.0) }
}
fn clampf(x: f32, a: f32, b: f32) -> f32 { x.max(a).min(b) }
fn smooth(x: f32) -> f32 { let x = clampf(x, 0.0, 1.0); x * x * (3.0 - 2.0 * x) }

// ---------------------------------------------------------------- film constants
const FPS: f32 = 30.0;
const DURATION: f32 = 60.0;
const NFRAMES: usize = (FPS * DURATION) as usize;
const SUBSTEPS: usize = 8;
const DECAY: f32 = 0.80;           // per-frame persistence of the glow buffer (trails)

// ---------------------------------------------------------------- the four attractors
const NA: usize = 4;
const NAMES: [&str; NA] = ["Lorenz", "Aizawa", "Thomas", "Halvorsen"];

/// dp/dt of attractor `i`, in its own coordinates.
fn field(i: usize, p: V) -> V {
    let V(x, y, z) = p;
    match i {
        0 => v(10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z),
        1 => {
            let (a, b, c, d, e, f) = (0.95, 0.7, 0.6, 3.5, 0.25, 0.1);
            v((z - b) * x - d * y, d * x + (z - b) * y,
              c + a * z - z * z * z / 3.0 - (x * x + y * y) * (1.0 + e * z) + f * z * x * x * x)
        }
        2 => { let b = 0.208186; v(y.sin() - b * x, z.sin() - b * y, x.sin() - b * z) }
        _ => {
            let a = 1.4; // 1.89 (used in the film) decays to a periodic orbit after ~40 time units
            v(-a * x - 4.0 * y - 4.0 * z - y * y, -a * y - 4.0 * z - 4.0 * x - z * z, -a * z - 4.0 * x - 4.0 * y - x * x)
        }
    }
}
// world <-> attractor coordinates: attr = CENTER + R(world) * SCALE.
// Lorenz and Aizawa have their symmetry axis along z, so swap y/z to make it "up".
const CENTER: [V; NA] = [v(0.0, 0.0, 23.6), v(0.0, 0.0, 0.7), v(0.0, 0.0, 0.0), v(-2.9, -2.9, -2.9)];
const SCALE: [f32; NA] = [22.0, 1.35, 3.6, 10.5];
/// attractor time per second of film, chosen so every attractor moves ~1 world unit/s
const SPEED: [f32; NA] = [0.232, 0.527, 5.0, 0.273];
const HUE: [f32; NA] = [0.90, 0.45, 0.13, 0.74]; // amber, teal, magenta, lime-gold

fn swap_yz(i: usize, p: V) -> V { if i < 2 { v(p.0, p.2, p.1) } else { p } }

/// Film-space velocity (world units per second) of the blended field.
fn world_vel(w: V, wts: &[f32; NA]) -> V {
    let mut out = V::default();
    for i in 0..NA {
        if wts[i] > 0.0 {
            let a = CENTER[i] + swap_yz(i, w) * SCALE[i];
            out = out + swap_yz(i, field(i, a)) * (wts[i] * SPEED[i] / SCALE[i]);
        }
    }
    out
}

// ---------------------------------------------------------------- timeline
// (start of hold, start of morph to next): hold 11 s, morph 3 s; ends back on Lorenz.
const SEG: [f32; 6] = [0.0, 12.0, 26.0, 40.0, 54.0, 999.0];
const SEG_ATTR: [usize; 5] = [0, 1, 2, 3, 0];
const MORPH: f32 = 3.0;

/// Blend weights of the four fields at film time t.
fn weights(t: f32) -> [f32; NA] {
    let mut w = [0.0f32; NA];
    let mut k = 0;
    while k + 1 < 5 && t >= SEG[k + 1] { k += 1; }
    // inside segment k: morph from previous attractor during its first MORPH seconds
    let s = if k == 0 { 1.0 } else { smooth((t - SEG[k]) / MORPH) };
    w[SEG_ATTR[k]] += s;
    if k > 0 { w[SEG_ATTR[k - 1]] += 1.0 - s; }
    w
}

struct Cam { pos: V, fw: V, rt: V, up: V, focal: f32 }
fn camera(t: f32) -> Cam {
    let a = 0.6 + 0.16 * t;
    let e = 0.28 + 0.16 * (0.21 * t).sin();
    let r = 3.5 - 0.25 * (0.13 * t).sin();
    camera_at(a, e, r, 2.6)
}
/// Orbit camera looking at the origin: azimuth a, elevation e (radians), distance r.
fn camera_at(a: f32, e: f32, r: f32, focal: f32) -> Cam {
    let pos = v(r * a.cos() * e.cos(), r * e.sin(), r * a.sin() * e.cos());
    let fw = (-pos).norm();
    let rt = v(0.0, 1.0, 0.0).cross(fw).norm();
    Cam { pos, fw, rt, up: fw.cross(rt), focal }
}

/// Inigo Quilez cosine palette.
fn palette(t: f32) -> V {
    let f = |d: f32| 0.55 + 0.45 * (2.0 * PI * (t + d)).cos();
    v(f(0.0), f(0.33), f(0.67))
}

/// Per-frame constants shared by every particle.
struct Params { t: f32, wts: [f32; NA], cam: Cam, hue: f32, dt: f32, spread: f32 }
fn params(fi: usize) -> Params {
    let t = fi as f32 / FPS;
    let wts = weights(t);
    let mut hue = 0.0;
    for i in 0..NA { hue += wts[i] * HUE[i]; }
    Params { t, wts, cam: camera(t), hue, dt: 1.0 / FPS / SUBSTEPS as f32, spread: 0.06 }
}

/// Params for a still (poster): one attractor, a chosen camera, wider colour spread.
/// `tscale` stretches the step: stills don't play back in real time, so slow
/// attractors (Lorenz, Aizawa, Halvorsen) can take bigger RK2 steps and settle sooner.
fn params_still(attr: usize, a: f32, e: f32, r: f32, focal: f32, spread: f32, tscale: f32) -> Params {
    let mut wts = [0.0f32; NA];
    wts[attr] = 1.0;
    Params { t: 0.0, wts, cam: camera_at(a, e, r, focal), hue: HUE[attr],
             dt: tscale / FPS / SUBSTEPS as f32, spread }
}

// ---------------------------------------------------------------- hashing
fn hash(mut x: u32) -> u32 {
    x ^= x >> 16; x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15; x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn rnd(a: u32, b: u32) -> f32 { (hash(a ^ hash(b.wrapping_add(0x9e3779b9))) >> 8) as f32 / 16777216.0 }

/// Initial / respawn position: uniform in a ball of radius 0.7.
fn spawn(i: u32, salt: u32) -> V {
    let u = rnd(i, salt * 3 + 1) * 2.0 - 1.0;
    let ph = rnd(i, salt * 3 + 2) * 2.0 * PI;
    let r = 0.7 * rnd(i, salt * 3 + 3).cbrt();
    let s = (1.0 - u * u).max(0.0).sqrt();
    v(r * s * ph.cos(), r * u, r * s * ph.sin())
}

/// Advance one particle by one substep (midpoint RK2). Returns (new pos, speed).
fn advance(p: V, pr: &Params) -> (V, f32) {
    let k1 = world_vel(p, &pr.wts);
    let k2 = world_vel(p + k1 * (0.5 * pr.dt), &pr.wts);
    (p + k2 * pr.dt, k2.len())
}

/// Project to pixel coords; returns (x, y, brightness) or None when behind / outside.
fn project(p: V, c: &Cam, w: usize, h: usize) -> Option<(usize, usize, f32)> {
    let d = p - c.pos;
    let z = d.dot(c.fw);
    if z < 0.2 { return None; }
    let hf = h as f32 * 0.5;
    let sx = w as f32 * 0.5 + d.dot(c.rt) / z * c.focal * hf;
    let sy = hf - d.dot(c.up) / z * c.focal * hf;
    if sx < 0.0 || sy < 0.0 || sx >= w as f32 || sy >= h as f32 { return None; }
    let near = 3.5 / z;
    Some((sx as usize, sy as usize, near * near))
}

/// Colour of a splat: hue drifts with the active attractor, shifts with speed.
fn splat_color(pr: &Params, speed: f32, i: u32) -> V {
    palette(pr.hue + pr.spread * clampf(speed * 0.6, 0.0, 2.0) + 0.04 * rnd(i, 77))
}

/// Background: deep blue-violet vertical gradient with a soft vignette.
fn background(x: usize, y: usize, w: usize, h: usize) -> V {
    let u = x as f32 / w as f32 * 2.0 - 1.0;
    let vv = y as f32 / h as f32;
    let vig = 1.0 - 0.55 * (u * u * 0.5 + (vv * 2.0 - 1.0).powi(2) * 0.6);
    v(0.010 + 0.012 * vv, 0.010 + 0.006 * vv, 0.028 + 0.020 * vv) * vig
}

fn escaped(p: V) -> bool { !(p.dot(p) < 6.0) } // also catches NaN

/// Splat energy: GAIN * (pixels / splats) keeps brightness independent of N and resolution.
const GAIN: f32 = 0.014;
/// Final grade (the cutile kernel implements the same formula on tiles).
fn grade(acc: V, bg: V) -> V {
    let f = |a: f32, b: f32| clampf(b + (1.0 - (-a).exp()).max(0.0).powf(0.9), 0.0, 1.0);
    v(f(acc.0, bg.0), f(acc.1, bg.1), f(acc.2, bg.2))
}

// ---------------------------------------------------------------- posters
/// Coverage of one pixel by a glyph/shape outline given as closed line segments
/// (x0, y0, x1, y1 in outline units, y up) at `segs[0..4n]`. (fx, fy) is the pixel
/// centre in outline units; `ppu` = pixels per unit. Nonzero winding decides
/// inside/outside, the distance to the nearest edge gives a 1-pixel anti-aliased ramp.
/// Raw pointer so the same code runs on the GPU (cuda-oxide) and on the CPU.
unsafe fn outline_coverage(segs: *const f32, n: usize, fx: f32, fy: f32, ppu: f32) -> f32 {
    let mut wind = 0i32;
    let mut d2 = 1.0e30f32;
    for k in 0..n {
        let (x0, y0, x1, y1) = unsafe { (*segs.add(4 * k), *segs.add(4 * k + 1), *segs.add(4 * k + 2), *segs.add(4 * k + 3)) };
        let cross = (x1 - x0) * (fy - y0) - (fx - x0) * (y1 - y0);
        if y0 <= fy {
            if y1 > fy && cross > 0.0 { wind += 1; }
        } else if y1 <= fy && cross < 0.0 {
            wind -= 1;
        }
        let (dx, dy) = (x1 - x0, y1 - y0);
        let t = clampf(((fx - x0) * dx + (fy - y0) * dy) / (dx * dx + dy * dy + 1e-12), 0.0, 1.0);
        let (ex, ey) = (x0 + dx * t - fx, y0 + dy * t - fy);
        d2 = d2.min(ex * ex + ey * ey);
    }
    let d = d2.sqrt() * ppu;
    if wind != 0 { clampf(0.5 + d, 0.0, 1.0) } else { clampf(0.5 - d, 0.0, 1.0) }
}

/// Poster paper: near-black ink with a faint glow of the accent colour behind the art.
fn poster_bg(x: usize, y: usize, w: usize, h: usize, cx: f32, cy: f32, accent: V) -> V {
    let (u, vv) = ((x as f32 - cx) / w as f32, (y as f32 - cy) / w as f32);
    let r2 = u * u + vv * vv;
    let yy = y as f32 / h as f32;
    v(0.010, 0.010, 0.016 + 0.006 * yy) + accent * (0.045 * (-r2 * 5.0).exp())
}

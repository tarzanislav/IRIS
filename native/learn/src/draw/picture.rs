//! A gray picture and what spoils it like a photo or a scan: a slight turn, uneven light, grain, blur, few pixels, JPEG. The
//! results are those of `Canvas` in `LineArtist.cs` to the bit; the work is arranged differently. The turn, the light, the
//! grain and the cut to whole numbers are done in one pass over the picture, eight rows at a time, and leave bytes; blur and
//! resampling go through a few rows of floats that stay in the cache. Nothing is written to memory in floats as a whole.

use std::array::from_fn;

use super::ink::Sheet;
use super::lanes::{Bytes8, Job, Lanes};
use super::noise::Leap;

/// A gray picture, 0 black … 255 white. Rows are stored longer than the picture is wide (whole blocks of 32), and there are more
/// of them (whole blocks of 8); what is there has no meaning.
#[derive(Default, Clone)]
pub struct Gray {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub pixels: Vec<u8>,
}

impl Gray {
    pub fn resize(&mut self, width: usize, height: usize) {
        (self.width, self.height, self.stride) = (width, height, width.next_multiple_of(32));
        let size = self.stride * height.next_multiple_of(8);
        if self.pixels.len() < size {
            self.pixels.resize(size, 0);
        }
    }

    pub fn row(&self, y: usize) -> &[u8] {
        &self.pixels[y * self.stride..][..self.width]
    }

    /// Eight bytes of eight rows from (x, y) on.
    #[inline(always)]
    fn block(&self, x: usize, y: usize) -> Bytes8 {
        let rows = &self.pixels[y * self.stride + x..];
        let row = |i: usize| *eight(rows, i * self.stride);
        [row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7)]
    }

    #[inline(always)]
    fn set_block(&mut self, x: usize, y: usize, block: &Bytes8) {
        let rows = &mut self.pixels[y * self.stride + x..];
        for (i, row) in block.iter().enumerate() {
            *eight_mut(rows, i * self.stride) = *row;
        }
    }
}

#[inline(always)]
fn eight<T>(values: &[T], at: usize) -> &[T; 8] {
    values[at..at + 8].try_into().expect("eight values")
}

#[inline(always)]
fn eight_mut<T>(values: &mut [T], at: usize) -> &mut [T; 8] {
    (&mut values[at..at + 8]).try_into().expect("eight values")
}

/// Uneven light: from left to right, and from the top down to 1.
#[derive(Clone, Copy)]
pub struct Light {
    pub left: f64,
    pub right: f64,
    pub top: f64,
}

/// Grain of the paper: how strong, and the state of its generator.
#[derive(Clone, Copy)]
pub struct Grain {
    pub sigma: f64,
    pub state: u64,
}

/// What makes bytes of a sheet.
pub struct Expose<'a> {
    pub sheet: &'a Sheet,
    /// counter-clockwise, in radians
    pub turn: Option<f64>,
    pub light: Option<Light>,
    pub grain: Option<Grain>,
    /// the light of each column, eight to a block
    pub columns: &'a mut Vec<[f64; 8]>,
    pub picture: &'a mut Gray,
}

/// A turn: the place on the sheet of the first pixel of a row, and the step to the next pixel.
struct Turn {
    cos: f64,
    sin: f64,
    center: (f64, f64),
    new_center: (f64, f64),
}

impl Turn {
    fn start(&self, y: usize) -> (f64, f64) {
        let dx = 0.5 - self.new_center.0;
        let dy = y as f64 + 0.5 - self.new_center.1;
        (
            self.cos * dx - self.sin * dy + self.center.0 - 0.5,
            self.sin * dx + self.cos * dy + self.center.1 - 0.5,
        )
    }
}

/// The numbers x for which `a + x · step` lies between `low` and `high` – for every a between the two given ones, or for some.
fn between((a, b): (f64, f64), step: f64, (low, high): (f64, f64), every: bool) -> (f64, f64) {
    let (a, b) = if every { (a, b) } else { (b, a) };
    if step == 0.0 {
        let inside = a >= low && b <= high;
        return if inside {
            (f64::MIN, f64::MAX)
        } else {
            (f64::MAX, f64::MIN)
        };
    }
    let (from, to) = ((low - a) / step, (high - b) / step);
    if step > 0.0 {
        (from, to)
    } else {
        (to, from)
    }
}

fn both(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0.max(b.0), a.1.min(b.1))
}

/// One pixel of a turned sheet.
fn turned_pixel(sheet: &Sheet, x: f64, y: f64) -> f32 {
    let (right, bottom) = (sheet.width as f64, sheet.height as f64);
    if x < -0.5 || y < -0.5 || x > right - 0.5 || y > bottom - 0.5 {
        return sheet.paper;
    }
    let (fx, fy) = (x.clamp(0.0, right - 1.0), y.clamp(0.0, bottom - 1.0));
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(sheet.width - 1), (y0 + 1).min(sheet.height - 1));
    let (ax, ay) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let along = |y: usize| {
        let (a, b) = (sheet.pixel(x0, y), sheet.pixel(x1, y));
        a + (b - a) * ax
    };
    let (top, bottom) = (along(y0), along(y1));
    top + (bottom - top) * ay
}

/// Eight pixels of eight rows of a turned sheet, all of them on it; the places move on by eight steps.
#[inline(always)]
fn turned<L: Lanes>(l: L, sheet: &Sheet, (sx, sy): (&mut L::D, &mut L::D), (cos, sin): (L::D, L::D)) -> [L::F; 8] {
    // the places of the eight columns, added up one after another as in C#
    let places: [(L::D, L::D); 8] = from_fn(|_| {
        let place = (*sx, *sy);
        (*sx, *sy) = (l.add_d(*sx, cos), l.add_d(*sy, sin));
        place
    });
    let stride = sheet.stride as i16;
    let base = -sheet.y0 * i32::from(stride) - sheet.x0;
    // what lies further from the ink than the stored part is paper, as its edge is
    let limits =
        |a: usize, before: i32, b: usize| (l.splat_d(f64::from((a as i32 - before).max(0))), l.splat_d(b as f64));
    let clamp = |v: L::D, (low, high): (L::D, L::D)| l.clamp_d(v, low, high);
    let rows = limits(sheet.top, 2, sheet.bottom);

    // The turn is slight, so eight pixels in a row nearly always come from between the same two rows of the sheet, each from one
    // column further than the one before it. A step is not longer than a column, so the last pixel tells it for all.
    let (x0, y0, _) = l.cells(places[0].0, places[0].1, stride, base);
    let across = |i: usize| l.to_f(l.sub_d(places[i].0, l.add_d(x0, l.splat_d(i as f64))));
    let down = |i: usize| l.to_f(l.sub_d(places[i].1, y0));
    let (zero, one) = (l.splat(0.0), l.splat(1.0));
    let (last_across, last_down) = (across(7), down(7));
    if l.above(zero, last_across) | l.above(zero, last_down) == 0 && l.above(one, last_down) == 0xFF {
        let columns = limits(sheet.left, 9, sheet.right);
        let (_, _, at) = l.cells(clamp(places[0].0, columns), clamp(places[0].1, rows), stride, base);
        let across = l.transpose(from_fn(|i| if i < 7 { across(i) } else { last_across }));
        let down = l.transpose(from_fn(|i| if i < 7 { down(i) } else { last_down }));
        return from_fn(|i| {
            let load = |at: usize| l.load(eight(&sheet.values, at));
            let mix = |a, b, part| l.add(a, l.mul(l.sub(b, a), part));
            let at = at[i] as usize;
            let above = mix(load(at), load(at + 1), across[i]);
            let below = mix(load(at + sheet.stride), load(at + sheet.stride + 1), across[i]);
            mix(above, below, down[i])
        });
    }
    let columns = limits(sheet.left, 2, sheet.right);
    l.transpose(places.map(|(x, y)| {
        let (fx, fy) = (clamp(x, columns), clamp(y, rows));
        let (ix, iy, at) = l.cells(fx, fy, stride, base);
        let (ax, ay) = (l.to_f(l.sub_d(fx, ix)), l.to_f(l.sub_d(fy, iy)));
        let below = at.map(|at| at + i32::from(stride));
        debug_assert!(at.iter().all(|&a| a >= 0));
        debug_assert!(below.iter().all(|&b| (b as usize) + 1 < sheet.values.len()));
        // SAFETY: the places are clamped to the stored part, which goes on for at least two rows and columns around the ink
        // (`Sheet`)
        let ((a, b), (c, d)) = unsafe { (l.pairs(&sheet.values, &at), l.pairs(&sheet.values, &below)) };
        let top = l.add(a, l.mul(l.sub(b, a), ax));
        let bottom = l.add(c, l.mul(l.sub(d, c), ax));
        l.add(top, l.mul(l.sub(bottom, top), ay))
    }))
}

impl Job for Expose<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        let Expose {
            sheet,
            turn,
            light,
            grain,
            columns,
            picture,
        } = self;
        let (sheet_width, sheet_height) = (sheet.width as f64, sheet.height as f64);
        let turn = turn.map(|angle| {
            let (cos, sin) = (angle.cos(), angle.sin());
            let width = ((sheet_width * cos).abs() + (sheet_height * sin).abs()).ceil();
            let height = ((sheet_width * sin).abs() + (sheet_height * cos).abs()).ceil();
            let turn = Turn {
                cos,
                sin,
                center: (sheet_width / 2.0, sheet_height / 2.0),
                new_center: (width / 2.0, height / 2.0),
            };
            (turn, width as usize, height as usize)
        });
        let (width, height) = turn.as_ref().map_or((sheet.width, sheet.height), |t| (t.1, t.2));
        let turn = turn.map(|t| t.0);
        picture.resize(width, height);

        if let Some(light) = light {
            let last = if width == 1 { f64::INFINITY } else { (width - 1) as f64 };
            columns.clear();
            columns.extend(
                (0..width)
                    .step_by(8)
                    .map(|x| from_fn(|i| light.left + (light.right - light.left) * ((x + i) as f64 / last))),
            );
        }
        let grain = grain.map(|g| {
            // rows 0 – 7 begin 0, 1, … rows of steps after the first; a band ends (after whole blocks) at most seven steps behind
            // the start of the next row, and the next band begins seven rows further
            let row = Leap::new(width);
            let mut states = [g.state; 8];
            for i in 1..8 {
                states[i] = row.one(states[i - 1]);
            }
            let scale = (g.sigma * (12.0f64 / 4.0).sqrt() / 65536.0) as f32;
            let next = Leap::new(8 * width - width.next_multiple_of(8));
            (l.splat(scale), l.load_u(&states), next)
        });
        let (scale, mut states, next) = match grain {
            Some((scale, states, next)) => (scale, states, Some(next)),
            None => (l.splat(0.0), l.load_u(&[0; 8]), None),
        };

        let plain = l.splat(sheet.paper);
        let bare = light.is_none() && next.is_none();
        for y in (0..height).step_by(8) {
            // the light of the rows
            let vertical: [f64; 8] = from_fn(|i| {
                light.map_or(1.0, |light| {
                    let part = if height == 1 {
                        1.0
                    } else {
                        (y + i) as f64 / (height - 1) as f64
                    };
                    light.top + (1.0 - light.top) * part
                })
            });
            // where on the sheet the rows lie, from which column on there may be ink, and up to where
            let starts: [(f64, f64); 8] = from_fn(|i| match &turn {
                Some(turn) => turn.start(y + i),
                None => (0.0, (y + i) as f64),
            });
            let (mut sx, mut sy) = (l.load_d(&starts.map(|s| s.0)), l.load_d(&starts.map(|s| s.1)));
            let (inked, inside) = match &turn {
                Some(turn) => {
                    let range = |v: [f64; 8]| v.iter().fold((f64::MAX, f64::MIN), |r, &v| (r.0.min(v), r.1.max(v)));
                    let (xs, ys) = (range(starts.map(|s| s.0)), range(starts.map(|s| s.1)));
                    let on = |x: (f64, f64), y: (f64, f64), every| {
                        both(between(xs, turn.cos, x, every), between(ys, turn.sin, y, every))
                    };
                    let side = |a: usize, b: usize| (a as f64 - 2.0, b as f64 + 1.0);
                    let far = |size: f64| (0.01, size - 1.01);
                    let columns = i16::try_from(sheet.stride).is_ok();
                    (
                        on(side(sheet.left, sheet.right), side(sheet.top, sheet.bottom), false),
                        match columns {
                            true => on(far(sheet_width), far(sheet_height), true),
                            false => (f64::MAX, f64::MIN),
                        },
                    )
                }
                None => {
                    let rows = y + 8 > sheet.top && y < sheet.bottom;
                    let columns = (sheet.left as f64, sheet.right as f64 - 1.0);
                    (if rows { columns } else { (f64::MAX, f64::MIN) }, (0.0, 0.0))
                }
            };
            for x in (0..width).step_by(8) {
                let (from, to) = (x as f64, (x + 7) as f64);
                let ink = to >= inked.0 && from <= inked.1;
                let mut block = [plain; 8];
                match &turn {
                    None if ink => {
                        block = from_fn(|i| {
                            let row = (y + i).clamp(sheet.top.max(1) - 1, sheet.bottom);
                            l.load(eight(&sheet.values, sheet.at(x as i32, row as i32)))
                        });
                    }
                    Some(turn) if from <= inked.1 => {
                        let steps = (l.splat_d(turn.cos), l.splat_d(turn.sin));
                        if ink && from >= inside.0 && to <= inside.1 {
                            block = turned(l, sheet, (&mut sx, &mut sy), steps);
                        } else if ink {
                            let columns = from_fn(|_| {
                                let (mut xs, mut ys) = ([0.0; 8], [0.0; 8]);
                                l.store_d(sx, &mut xs);
                                l.store_d(sy, &mut ys);
                                (sx, sy) = (l.add_d(sx, steps.0), l.add_d(sy, steps.1));
                                l.load(&from_fn(|i| turned_pixel(sheet, xs[i], ys[i])))
                            });
                            block = l.transpose(columns);
                        } else {
                            for _ in 0..8 {
                                (sx, sy) = (l.add_d(sx, steps.0), l.add_d(sy, steps.1));
                            }
                        }
                    }
                    _ => {}
                }
                if bare && !ink {
                    picture.set_block(x, y, &[[sheet.paper as u8; 8]; 8]);
                    continue;
                }
                if light.is_some() {
                    let across = l.load_d(&columns[x / 8]);
                    for (row, &down) in block.iter_mut().zip(&vertical) {
                        *row = l.mul(*row, l.to_f(l.mul_d(across, l.splat_d(down))));
                    }
                }
                if next.is_some() {
                    let grains = from_fn(|_| {
                        states = l.step_u(states);
                        l.mul(l.quarters(states), scale)
                    });
                    for (row, grains) in block.iter_mut().zip(l.transpose(grains)) {
                        *row = l.add(*row, grains);
                    }
                }
                picture.set_block(x, y, &l.cut_down(block));
            }
            if let Some(next) = next {
                states = next.eight(l, states);
            }
        }
    }
}

/// A Gaussian blur made of three box blurs in each direction, in place. Sums run along rows and columns; the rows of floats a
/// box needs are kept in a ring of sixteen, and each of the three takes over from the one before it as rows come out of it.
pub struct Blur<'a> {
    pub picture: &'a mut Gray,
    pub sigma: f64,
    pub desk: &'a mut BlurDesk,
}

/// Memory of the blur.
#[derive(Default)]
pub struct BlurDesk {
    boxes: [BoxDesk; 3],
    /// eight rows as columns, with four more at the start and sixteen at the end
    strip: Vec<[f32; 8]>,
    line: Vec<f32>,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct BoxDesk {
    /// eight rows that come in
    band: Vec<f32>,
    /// sixteen rows blurred along themselves
    ring: Vec<f32>,
    /// the running sum of each column
    sums: Vec<f32>,
}

/// How far a box of the blur has got.
#[derive(Clone, Copy, Default)]
struct Progress {
    /// rows waiting in the band
    waiting: usize,
    /// rows that came into the ring
    came: usize,
    /// rows that went out
    went: usize,
}

/// The radii of the boxes: widths whose variances add up to σ², the ones that change nothing left out.
fn radii(sigma: f64) -> Vec<usize> {
    let ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
    let mut lower = ideal.floor() as i32;
    if lower % 2 == 0 {
        lower -= 1;
    }
    let square = f64::from(3 * lower * lower);
    let of_lower = (12.0 * sigma * sigma - square - f64::from(12 * lower) - 9.0) / (-4.0 * f64::from(lower) - 4.0);
    let of_lower = of_lower.round_ties_even() as i32;
    let widths = (0..3).map(|pass| if pass < of_lower { lower } else { lower + 2 });
    widths.map(|w| (w as usize - 1) / 2).filter(|&r| r > 0).collect()
}

impl Job for Blur<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        const RING: usize = 16;
        let Blur { picture, sigma, desk } = self;
        let radii = if sigma <= 0.05 { Vec::new() } else { radii(sigma) };
        let Some(last) = radii.len().checked_sub(1) else {
            return;
        };
        let (width, height, stride) = (picture.width, picture.height, picture.stride);
        for d in &mut desk.boxes {
            d.band.resize(8 * stride, 0.0);
            d.ring.resize(RING * stride, 0.0);
            d.sums.clear();
            d.sums.resize(stride, 0.0);
        }
        desk.line.resize(stride, 0.0);
        desk.strip.resize(stride + 20, [0.0; 8]);
        let mut progress = [Progress::default(); 3];
        while progress[last].went < height {
            for (i, &radius) in radii.iter().enumerate() {
                let now = progress[i];
                let scale = 1.0 / (2 * radius + 1) as f32;
                // eight more rows into the ring, blurred along themselves, when nothing needed is overwritten
                let whole = if i == 0 {
                    now.came < height
                } else {
                    now.waiting == 8 || (now.waiting > 0 && now.came + now.waiting == height)
                };
                let (these, following) = desk.boxes.split_at_mut(i + 1);
                let BoxDesk { band, ring, sums } = &mut these[i];
                if whole && now.came + 8 <= now.went.saturating_sub(radius) + RING {
                    let at = now.came % RING * stride;
                    let rows = &mut ring[at..at + 8 * stride];
                    if i == 0 {
                        for (y, target) in (now.came..height).zip(rows.chunks_exact_mut(stride)) {
                            box_bytes(picture.row(y), radius, scale, &mut desk.bytes, target);
                        }
                        progress[0].came = height.min(now.came + 8);
                    } else {
                        box_rows(l, band, now.waiting, width, radius, scale, &mut desk.strip, rows);
                        progress[i].came += now.waiting;
                        progress[i].waiting = 0;
                    }
                }
                // rows whose neighbours have all come go out
                loop {
                    let y = progress[i].went;
                    if y == height || (y + radius + 1).min(height - 1) >= progress[i].came {
                        break;
                    }
                    let row = |y: usize| &ring[y % RING * stride..][..stride];
                    if y == 0 {
                        for k in 0..=2 * radius {
                            let entering = row(k.saturating_sub(radius).min(height - 1));
                            sums.iter_mut().zip(entering).for_each(|(sum, v)| *sum += v);
                        }
                    }
                    let target = match following.first_mut() {
                        Some(next) if i < last => {
                            let waiting = progress[i + 1].waiting;
                            if waiting == 8 {
                                break;
                            }
                            progress[i + 1].waiting += 1;
                            &mut next.band[waiting * stride..][..stride]
                        }
                        _ => &mut desk.line[..],
                    };
                    let (enter, leave) = (row((y + radius + 1).min(height - 1)), row(y.saturating_sub(radius)));
                    for (((target, sum), enter), leave) in target.iter_mut().zip(&mut *sums).zip(enter).zip(leave) {
                        *target = *sum * scale;
                        *sum += enter - leave;
                    }
                    if i == last {
                        to_bytes(l, &desk.line, &mut picture.pixels[y * stride..][..stride]);
                    }
                    progress[i].went += 1;
                }
            }
        }
    }
}

/// Rounds a row of whole blocks into bytes.
#[inline(always)]
fn to_bytes<L: Lanes>(l: L, values: &[f32], bytes: &mut [u8]) {
    let (values, _) = values.as_chunks::<32>();
    let (bytes, _) = bytes.as_chunks_mut::<32>();
    for (from, to) in values.iter().zip(bytes) {
        *to = l.to_bytes(from_fn(|i| l.load(eight(from, 8 * i))));
    }
}

/// The means of `2 · radius + 1` neighbours in a row of bytes; the sums are whole numbers, so they need not run.
#[inline(always)]
fn box_bytes(row: &[u8], radius: usize, scale: f32, padded: &mut Vec<u8>, target: &mut [f32]) {
    let (first, last) = (row[0], row[row.len() - 1]);
    padded.clear();
    padded.extend(std::iter::repeat_n(first, radius));
    padded.extend_from_slice(row);
    padded.extend(std::iter::repeat_n(last, radius));
    if radius == 1 {
        for (target, v) in target.iter_mut().zip(padded.windows(3)) {
            *target = f32::from(u16::from(v[0]) + u16::from(v[1]) + u16::from(v[2])) * scale;
        }
    } else {
        for (target, v) in target.iter_mut().zip(padded.windows(2 * radius + 1)) {
            *target = f32::from(v.iter().map(|&v| u16::from(v)).sum::<u16>()) * scale;
        }
    }
}

/// The means of `2 · radius + 1` neighbours along eight rows (of which `rows` are there) with running sums.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn box_rows<L: Lanes>(
    l: L,
    band: &[f32],
    rows: usize,
    width: usize,
    radius: usize,
    scale: f32,
    strip: &mut [[f32; 8]],
    target: &mut [f32],
) {
    const BEFORE: usize = 4;
    let stride = band.len() / 8;
    for x in (0..width).step_by(8) {
        let block = l.transpose(from_fn(|i| l.load(eight(band, i.min(rows - 1) * stride + x))));
        for (value, column) in block.into_iter().zip(&mut strip[BEFORE + x..BEFORE + x + 8]) {
            l.store(value, column);
        }
    }
    let (first, last) = (strip[BEFORE], strip[BEFORE + width - 1]);
    strip[..BEFORE].fill(first);
    strip[BEFORE + width..].fill(last);
    let mut sum = l.splat(0.0);
    for column in &strip[BEFORE - radius..=BEFORE + radius] {
        sum = l.add(sum, l.load(column));
    }
    let scale = l.splat(scale);
    for x in (0..width).step_by(8) {
        let enter = &strip[BEFORE + x + radius + 1..][..8];
        let leave = &strip[BEFORE + x - radius..][..8];
        let block = from_fn(|i| {
            let mean = l.mul(sum, scale);
            sum = l.add(sum, l.sub(l.load(&enter[i]), l.load(&leave[i])));
            mean
        });
        for (i, row) in l.transpose(block).into_iter().enumerate() {
            l.store(row, eight_mut(target, i * stride + x));
        }
    }
}

/// Another size: the mean of the covered area when smaller, between two neighbours when larger. Rows first, eight at a time
/// into a ring of sixteen, then columns.
pub struct Resample<'a> {
    pub from: &'a Gray,
    pub to: &'a mut Gray,
    pub desk: &'a mut ResampleDesk,
}

/// Memory of the resampling.
#[derive(Default)]
pub struct ResampleDesk {
    strip: Vec<[f32; 8]>,
    ring: Vec<f32>,
    line: Vec<f32>,
    across: Weights,
    down: Weights,
}

/// The cells of the source each cell of the target takes, and how much of each.
#[derive(Default)]
pub(super) struct Weights {
    first: Vec<usize>,
    /// cells taken
    count: Vec<usize>,
    /// `taps` for each target
    weights: Vec<f32>,
    taps: usize,
}

impl Weights {
    pub fn set(&mut self, source: usize, target: usize) {
        let scale = source as f64 / target as f64;
        self.taps = if scale >= 1.0 { scale.ceil() as usize + 1 } else { 2 };
        self.first.clear();
        self.count.clear();
        self.weights.clear();
        self.weights.resize(target * self.taps, 0.0);
        for (t, weights) in self.weights.chunks_exact_mut(self.taps).enumerate() {
            let (first, count);
            if scale >= 1.0 {
                let from = t as f64 * scale;
                let to = (source as f64).min(from + scale);
                first = from as usize;
                count = (source.min(to.ceil() as usize) - first).min(weights.len());
                let mut total = 0.0;
                for (k, weight) in weights.iter_mut().take(count).enumerate() {
                    let part = ((first + k + 1) as f64).min(to) - ((first + k) as f64).max(from);
                    *weight = part as f32;
                    total += part;
                }
                weights.iter_mut().take(count).for_each(|w| *w /= total as f32);
            } else {
                let place = ((t as f64 + 0.5) * scale - 0.5).clamp(0.0, (source - 1) as f64);
                first = (place as usize).min(source.saturating_sub(2));
                let fraction = (place - first as f64) as f32;
                (count, weights[0], weights[1]) = if source > 1 {
                    (2, 1.0 - fraction, fraction)
                } else {
                    (1, 1.0, 0.0)
                };
            }
            self.first.push(first);
            self.count.push(count);
        }
    }

    pub fn of(&self, t: usize) -> (usize, &[f32]) {
        (self.first[t], &self.weights[t * self.taps..][..self.count[t]])
    }
}

impl Job for Resample<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        const RING: usize = 16;
        let Resample { from, to, desk } = self;
        let (width, stride) = (to.width, to.stride);
        desk.across.set(from.width, width);
        desk.down.set(from.height, to.height);
        assert!(desk.down.taps <= 9, "the ring holds the rows of a target row");
        desk.strip.resize(from.stride, [0.0; 8]);
        desk.ring.resize(RING * stride, 0.0);
        desk.line.resize(stride, 0.0);
        let mut came = 0;
        for y in 0..to.height {
            let (first, weights) = desk.down.of(y);
            while came < first + weights.len() {
                for x in (0..from.width).step_by(8) {
                    let columns = l.columns(&from.block(x, came));
                    for (value, column) in columns.into_iter().zip(&mut desk.strip[x..x + 8]) {
                        l.store(value, column);
                    }
                }
                let ring = &mut desk.ring[came % RING * stride..][..8 * stride];
                let taps = desk.across.taps;
                let targets = desk.across.first.iter().zip(&desk.across.count);
                let mut targets = targets.zip(desk.across.weights.chunks_exact(taps));
                for x in (0..width).step_by(8) {
                    let mut block = [l.splat(0.0); 8];
                    for value in &mut block {
                        let Some(((&first, &count), weights)) = targets.next() else {
                            break;
                        };
                        let cells = &desk.strip[first..first + count];
                        *value = match (cells, weights) {
                            ([a, b], [v, w, ..]) => l.add(l.mul(l.splat(*v), l.load(a)), l.mul(l.splat(*w), l.load(b))),
                            _ => weighted(l, cells, &weights[..count]),
                        };
                    }
                    for (i, row) in l.transpose(block).into_iter().enumerate() {
                        l.store(row, eight_mut(ring, i * stride + x));
                    }
                }
                came += 8;
            }
            let row = |k: usize| &desk.ring[(first + k) % RING * stride..][..stride];
            if let &[a, b] = weights {
                for ((target, v), w) in desk.line.iter_mut().zip(row(0)).zip(row(1)) {
                    *target = a * v + b * w;
                }
            } else {
                desk.line.fill(0.0);
                for (k, weight) in weights.iter().enumerate() {
                    desk.line
                        .iter_mut()
                        .zip(row(k))
                        .for_each(|(target, v)| *target += weight * v);
                }
            }
            to_bytes(l, &desk.line, &mut to.pixels[y * stride..][..stride]);
        }
    }
}

#[inline(always)]
fn weighted<L: Lanes>(l: L, cells: &[[f32; 8]], weights: &[f32]) -> L::F {
    let part = |i: usize| l.mul(l.splat(weights[i]), l.load(&cells[i]));
    let mut sum = part(0);
    for i in 1..weights.len() {
        sum = l.add(sum, part(i));
    }
    sum
}

/// What a JPEG of a quality (1 – 100) makes of the picture: blocks of 8 × 8 through the cosine transform, their
/// frequencies rounded by the usual table of brightness scaled by the quality, and back.
pub struct Jpeg<'a> {
    pub picture: &'a mut Gray,
    pub quality: u32,
}

/// Steps of the frequencies in ITU-T T.81, table K.1.
const LUMINANCE: [[u8; 8]; 8] = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
];

/// The orthonormal cosine transform: `[u][x]`, and the same turned, `[x][u]`.
fn cosines() -> &'static [[[f32; 8]; 8]; 2] {
    static COSINES: std::sync::LazyLock<[[[f32; 8]; 8]; 2]> = std::sync::LazyLock::new(|| {
        let of = |u: usize, x: usize| {
            let scale = if u == 0 { 0.125f64.sqrt() } else { 0.5 };
            (scale * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos()) as f32
        };
        [from_fn(|u| from_fn(|x| of(u, x))), from_fn(|x| from_fn(|u| of(u, x)))]
    });
    &COSINES
}

impl Job for Jpeg<'_> {
    type Out = ();

    #[inline(always)]
    fn run<L: Lanes>(self, l: L) {
        let Jpeg { picture, quality } = self;
        let factor = if quality < 50 {
            5000 / quality
        } else {
            200 - 2 * quality
        };
        let steps = LUMINANCE.map(|row| row.map(|v| ((u32::from(v) * factor + 50) / 100).clamp(1, 255) as f32));
        let [rows, columns] = cosines();
        let (width, height) = (picture.width, picture.height);
        // a block of one gray stays one gray: computed once for each
        let mut flat: [Option<u8>; 256] = [None; 256];
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let mut block = picture.block(x, y);
                // beyond the edge the last column and the last row go on
                if x + 8 > width {
                    let last = width - x - 1;
                    for row in &mut block {
                        let v = row[last];
                        row[last..].fill(v);
                    }
                }
                if y + 8 > height {
                    let last = height - y - 1;
                    let row = block[last];
                    block[last..].fill(row);
                }
                let gray = block[0][0];
                let same = block == [[gray; 8]; 8];
                if let (true, Some(gray)) = (same, flat[usize::from(gray)]) {
                    picture.set_block(x, y, &[[gray; 8]; 8]);
                    continue;
                }
                let middle = l.splat(128.0);
                let mut values = [[0.0; 8]; 8];
                for (row, bytes) in values.iter_mut().zip(&block) {
                    l.store(l.sub(l.widen(bytes), middle), row);
                }
                // the frequencies along the rows, then along the columns
                let along = values.map(|row| combine(l, &row, columns));
                let mut kept = [[0.0; 8]; 8];
                let mut present = [0; 8];
                for v in 0..8 {
                    let mut frequencies = l.mul(l.splat(rows[v][0]), along[0]);
                    for i in 1..8 {
                        frequencies = l.add(frequencies, l.mul(l.splat(rows[v][i]), along[i]));
                    }
                    let steps = l.load(&steps[v]);
                    let whole = l.round(l.div(frequencies, steps));
                    present[v] = l.above(l.abs(whole), l.splat(0.0));
                    l.store(l.mul(whole, steps), &mut kept[v]);
                }
                // back, without the frequencies that were rounded away
                let mut result = [l.splat(0.0); 8];
                for v in 0..8 {
                    if present[v] == 0 {
                        continue;
                    }
                    let row = combine(l, &kept[v], rows);
                    for (value, &cosine) in result.iter_mut().zip(&rows[v]) {
                        *value = l.add(*value, l.mul(l.splat(cosine), row));
                    }
                }
                let result = result.map(|v| l.add(v, middle));
                let low = l.to_bytes([result[0], result[1], result[2], result[3]]);
                let high = l.to_bytes([result[4], result[5], result[6], result[7]]);
                let result: Bytes8 = from_fn(|i| *eight(if i < 4 { &low } else { &high }, i % 4 * 8));
                if same {
                    flat[usize::from(gray)] = (result == [[result[0][0]; 8]; 8]).then_some(result[0][0]);
                }
                picture.set_block(x, y, &result);
            }
        }
    }
}

/// Σ `values[i]` · `rows[i]`.
#[inline(always)]
fn combine<L: Lanes>(l: L, values: &[f32; 8], rows: &[[f32; 8]; 8]) -> L::F {
    let mut sum = l.mul(l.splat(values[0]), l.load(&rows[0]));
    for i in 1..8 {
        sum = l.add(sum, l.mul(l.splat(values[i]), l.load(&rows[i])));
    }
    sum
}

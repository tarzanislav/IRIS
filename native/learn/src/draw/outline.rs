//! Outlines of glyphs: contours of points as the font files have them, and the same contours as strokes ready to be drawn.

/// What a point of a contour is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// on the curve
    On,
    /// a control point of a quadratic curve; between two of them in a row lies a point on the curve
    Quadratic,
    /// a control point of a cubic curve, always two before a point on the curve
    Cubic,
}

/// A point in font units.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub kind: Kind,
}

/// The points of one closed contour.
pub type Contour = Vec<Point>;

/// A place in font units.
pub type Place = (f32, f32);

/// Half way between two places – or a place itself, when both are the same. The half is taken only after both are in pixels, as
/// in C#: the rounding decides the last bit.
pub type Between = (Place, Place);

/// A curve with `CONTROLS` control points, from where the one before it ended. A line is a curve as well, with control points on
/// it, so the same steps draw everything.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Curve<const CONTROLS: usize> {
    pub controls: [Place; CONTROLS],
    pub end: Between,
    /// Nothing is drawn: a new contour begins at the end. The contour before it has come back to where it began.
    pub begins: bool,
}

/// The contours of a glyph, one after another: quadratic curves of TrueType or cubic ones of PostScript.
#[derive(Clone, PartialEq, Debug)]
pub enum Curves {
    Quadratic(Box<[Curve<1>]>),
    Cubic(Box<[Curve<2>]>),
}

/// A glyph ready to be drawn.
#[derive(Clone, PartialEq, Debug)]
pub struct Outline {
    curves: Curves,
    /// the lowest and the highest coordinates of all the points
    bounds: Option<(Place, Place)>,
}

impl Outline {
    pub fn new(contours: &[Contour]) -> Self {
        let points = || contours.iter().flatten();
        let extent = |of: fn(&Point) -> f32| {
            // a coordinate that is no number makes the bounds infinite
            let every = points().map(of).map(|v| {
                if v.is_finite() {
                    (v, v)
                } else {
                    (f32::NEG_INFINITY, f32::INFINITY)
                }
            });
            every.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        };
        let bounds = extent(|p| p.x).zip(extent(|p| p.y));
        Self {
            curves: if points().any(|p| p.kind == Kind::Cubic) {
                Curves::Cubic(collect(contours, cubic))
            } else {
                Curves::Quadratic(collect(contours, quadratic))
            },
            bounds: bounds.map(|((left, right), (low, high))| ((left, low), (right, high))),
        }
    }

    pub fn curves(&self) -> &Curves {
        &self.curves
    }

    /// The box around all the points, control points as well; `None` when there are none.
    pub fn bounds(&self) -> Option<(Place, Place)> {
        self.bounds
    }

    pub fn is_empty(&self) -> bool {
        self.bounds.is_none()
    }
}

fn place(p: &Point) -> Place {
    (p.x, p.y)
}

/// The part `t` of the way from one place to another.
fn along(a: Between, b: Between, t: f32) -> Place {
    let middle = |b: Between| ((b.0 .0 + b.1 .0) / 2.0, (b.0 .1 + b.1 .1) / 2.0);
    let (a, b) = (middle(a), middle(b));
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

/// The points of a contour from the one after its start on, with the start as the last one.
fn after(points: &[Point], start: usize) -> impl Iterator<Item = &Point> {
    let (before, after) = points.split_at(start + 1);
    after.iter().chain(before)
}

/// All contours traced into one list.
fn collect<const N: usize>(contours: &[Contour], trace: fn(&[Point], &mut Trace<N>) -> Option<()>) -> Box<[Curve<N>]> {
    let mut all = Trace(Vec::new());
    for contour in contours {
        // a contour without a place to begin is left out
        let _ = trace(contour, &mut all);
    }
    all.0.into()
}

/// The curves so far.
struct Trace<const N: usize>(Vec<Curve<N>>);

impl<const N: usize> Trace<N> {
    fn begin(&mut self, start: Between) {
        self.0.push(Curve {
            controls: [start.0; N],
            end: start,
            begins: true,
        });
    }

    fn curve(&mut self, controls: [Place; N], end: Between) {
        self.0.push(Curve {
            controls,
            end,
            begins: false,
        });
    }

    fn line(&mut self, end: Between) {
        let from = self.now();
        let part = |i: usize| (i + 1) as f32 / (N + 1) as f32;
        self.curve(std::array::from_fn(|i| along(from, end, part(i))), end);
    }

    /// Where the last curve ended.
    fn now(&self) -> Between {
        self.0.last().map_or_else(Between::default, |c| c.end)
    }

    fn close(&mut self, start: Between) {
        if self.now() != start {
            self.line(start);
        }
    }
}

fn quadratic(points: &[Point], trace: &mut Trace<1>) -> Option<()> {
    let twice = |p: &Point| (place(p), place(p));
    let on = points.iter().position(|p| p.kind == Kind::On);
    // without a point on the curve it begins between the first and the last control point
    let start = match on {
        Some(on) => twice(&points[on]),
        None => (place(points.first()?), place(points.last()?)),
    };
    trace.begin(start);
    let mut control: Option<Place> = None;
    for point in after(points, on.unwrap_or(points.len() - 1)) {
        let on = point.kind == Kind::On;
        match control {
            Some(c) if on => trace.curve([c], twice(point)),
            // between two control points in a row lies a point on the curve
            Some(c) => trace.curve([c], (c, place(point))),
            None if on => trace.line(twice(point)),
            None => {}
        }
        control = (!on).then(|| place(point));
    }
    if let Some(c) = control {
        trace.curve([c], start);
    }
    trace.close(start);
    Some(())
}

fn cubic(points: &[Point], trace: &mut Trace<2>) -> Option<()> {
    let on = points.iter().position(|p| p.kind == Kind::On)?;
    let start = place(&points[on]);
    trace.begin((start, start));
    let mut around = after(points, on);
    while let Some(point) = around.next() {
        let p = place(point);
        if point.kind == Kind::Cubic {
            // always two control points and the end; a contour cut short ends at its start
            let mut next = || around.next().map_or(start, place);
            let (second, end) = (next(), next());
            trace.curve([p, second], (end, end));
        } else {
            trace.line((p, p));
        }
    }
    trace.close((start, start));
    Some(())
}

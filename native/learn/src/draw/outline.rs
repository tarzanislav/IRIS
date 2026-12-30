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

/// One stroke from where the one before it ended. The halves are taken only after the points are in pixels, as in C#: the
/// rounding decides the last bit.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stroke {
    /// begins a contour
    Start(Place),
    /// begins a contour half way between two control points
    StartBetween(Place, Place),
    Line(Place),
    /// a quadratic curve: the control point and the end
    Curve(Place, Place),
    /// a quadratic curve that ends half way to the next control point
    CurveTowards(Place, Place),
    /// a quadratic curve that ends where the contour began
    CurveHome(Place),
    /// a cubic curve: two control points and the end
    Cubic(Place, Place, Place),
    /// a line to where the contour began, if it is not there yet
    Close,
}

/// The strokes of a glyph.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Outline(Box<[Stroke]>);

impl Outline {
    pub fn new(contours: &[Contour]) -> Self {
        let mut strokes = Vec::with_capacity(contours.iter().map(|c| c.len() + 2).sum());
        contours.iter().for_each(|c| trace(c, &mut strokes));
        Self(strokes.into())
    }

    pub fn strokes(&self) -> &[Stroke] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn trace(points: &[Point], strokes: &mut Vec<Stroke>) {
    let place = |p: &Point| (p.x, p.y);
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return;
    };
    let on = points.iter().position(|p| p.kind == Kind::On);
    strokes.push(match on {
        Some(on) => Stroke::Start(place(&points[on])),
        None => Stroke::StartBetween(place(first), place(last)),
    });
    // all the points after the start, the start itself as the last one
    let (before, after) = points.split_at(on.map_or(0, |on| on + 1));
    let around: Vec<&Point> = after.iter().chain(before).collect();
    let mut control: Option<Place> = None;
    let mut n = 0;
    while let Some(&point) = around.get(n) {
        let p = place(point);
        match point.kind {
            Kind::Cubic => {
                let at = |i: usize| place(around[(n + i) % around.len()]);
                strokes.push(Stroke::Cubic(p, at(1), at(2)));
                n += 2;
            }
            Kind::On => strokes.push(match control.take() {
                Some(c) => Stroke::Curve(c, p),
                None => Stroke::Line(p),
            }),
            Kind::Quadratic => {
                if let Some(c) = control.replace(p) {
                    strokes.push(Stroke::CurveTowards(c, p));
                }
            }
        }
        n += 1;
    }
    strokes.extend(control.map(Stroke::CurveHome));
    strokes.push(Stroke::Close);
}

//! Tests of the drawing against the C# learning: the same lines from the same seeds, to the bit. The fonts are invented here –
//! shapes made of arithmetic, with every way to write an outline, a map of characters and kerning that the reader knows.
//!
//! `testdata/lines.txt` was written by `tools/native/draw` (C#) from the two fonts beside it. The fonts are written by
//! `cargo test --release write_fonts -- --ignored`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use iris_core::kernels::KernelPath;
use iris_core::team;

use super::font::FontFace;
use super::outline::Outline;
use super::random::Random;
use super::texts::{Language, LineTexts, Reader, Sentences, CHARSET};
use super::*;

fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata")
}

/// Big-endian numbers one after another.
#[derive(Default, Clone)]
struct Bytes(Vec<u8>);

impl Bytes {
    fn w(mut self, values: &[i32]) -> Self {
        values.iter().for_each(|&v| self.0.extend((v as u16).to_be_bytes()));
        self
    }

    fn l(mut self, values: &[usize]) -> Self {
        values.iter().for_each(|&v| self.0.extend((v as u32).to_be_bytes()));
        self
    }

    fn b(mut self, bytes: &[u8]) -> Self {
        self.0.extend(bytes);
        self
    }

    fn even(mut self) -> Self {
        self.0.resize(self.0.len().next_multiple_of(4), 0);
        self
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

/// Glyph 0 is empty, glyph i + 1 belongs to the i-th character.
fn characters() -> Vec<char> {
    CHARSET.chars().collect()
}

fn font_file(version: usize, tables: &[(&[u8; 4], Bytes)]) -> Vec<u8> {
    let mut head = Bytes::default().l(&[version]).w(&[tables.len() as i32, 0, 0, 0]);
    let mut body = Bytes::default();
    let start = 12 + 16 * tables.len();
    for (tag, table) in tables {
        head = head.b(*tag).l(&[0, start + body.len(), table.len()]);
        body = body.b(&table.0).even();
    }
    head.b(&body.0).0
}

/// The tables both kinds of fonts have; 1000 units per em.
fn common(name: &str, cmap: Bytes) -> Vec<(&'static [u8; 4], Bytes)> {
    let count = characters().len() as i32 + 1;
    let head = Bytes::default().w(&[1, 0, 1, 0, 0, 0, 0, 0, 0, 1000]).b(&[0; 34]);
    let hhea = Bytes::default().w(&[1, 0, 780, -240]).b(&[0; 26]).w(&[count - 3]);
    // the last three glyphs share the advance of the one before them
    let advances = (0..count - 3).fold(Bytes::default(), |b, g| b.w(&[300 + g * 37 % 350, 10]));
    let unicode: Vec<i32> = name.encode_utf16().map(i32::from).collect();
    let name = Bytes::default()
        .w(&[0, 1, 18, 3, 1, 0x409, 4, 2 * unicode.len() as i32, 0])
        .w(&unicode);
    vec![
        (b"head", head),
        (b"hhea", hhea),
        (b"maxp", Bytes::default().l(&[0x5000]).w(&[count])),
        (b"hmtx", advances),
        (b"name", name),
        (b"cmap", cmap),
    ]
}

/// Places around an ellipse-like shape that differ for each glyph.
fn shape(g: i32, points: i32, big: bool) -> Vec<(i32, i32)> {
    let (width, height) = (250 + g * 37 % 230, 380 + g * 53 % 330);
    (0..points)
        .map(|i| {
            let angle = f64::from(i) * std::f64::consts::TAU / f64::from(points);
            let radius = if big { 0.5 } else { 0.22 } * (1.0 + 0.2 * f64::from((g + i) * 7 % 5 - 2));
            let x = f64::from(width) * (0.55 + radius * angle.cos());
            let y = f64::from(height) * (0.45 + radius * angle.sin()) - f64::from(g % 4 * 40);
            (x as i32, y as i32)
        })
        .collect()
}

/// TrueType: contours with all mixtures of points on and off the curve, composite glyphs moved, scaled, turned and matched by
/// points, short and long coordinates, repeated flags; a map of format 4, both with differences and with an array; kern.
fn true_type() -> Vec<u8> {
    let characters = characters();
    let count = characters.len() as i32;
    let mut glyphs = Bytes::default();
    let mut places = vec![0, 0];
    for g in 1..=count {
        if characters[g as usize - 1] == ' ' {
            places.push(glyphs.len() / 2);
            continue;
        }
        let composite = g > 60 && g % 5 == 0;
        glyphs = if composite {
            let (first, second) = (g - 27, g - 31);
            let quarter = 1 << 12;
            let start = glyphs.w(&[-1, 0, 0, 0, 0]);
            // words, offsets as numbers, more to come
            let start = start.w(&[0x23, first, 20, -30]);
            match g % 4 {
                0 => start.w(&[0x0B, second, 200, 150, 2 * quarter]),
                1 => start.w(&[0x43 | 0x800, second, -100, 90, 3 * quarter, 2 * quarter]),
                2 => start
                    .w(&[0x82, second])
                    .b(&[30, 0xE0])
                    .w(&[2 * quarter, quarter, -quarter, 2 * quarter]),
                // the second point of the component on the first one
                _ => start.w(&[0x08, second]).b(&[1, 2]).w(&[3 * quarter]),
            }
        } else {
            let two = g % 3 == 0;
            let (outer, inner) = (5 + g % 7, 4 + g % 3);
            let mut points = shape(g, outer, true);
            let mut ends = vec![outer - 1];
            if two {
                points.extend(shape(g + 1, inner, false).into_iter().rev());
                ends.push(outer + inner - 1);
            }
            let mut on: Vec<bool> = (0..outer).map(|i| (i * (g % 5) + g / 5) % 3 != 0).collect();
            // the inner contour may have no point on the curve at all
            on.extend((outer..points.len() as i32).map(|i| g % 2 == 0 && i % 2 == 0));
            let mut flags = Vec::new();
            let (mut xs, mut ys) = (Bytes::default(), Bytes::default());
            let mut before = (0, 0);
            for (&(x, y), &on) in points.iter().zip(&on) {
                let mut flag = u8::from(on);
                let mut coordinate = |out: &mut Bytes, step: i32, short: u8, same: u8| {
                    if step == 0 {
                        flag |= same;
                    } else if step.abs() < 256 {
                        flag |= short | if step > 0 { same } else { 0 };
                        out.0.push(step.unsigned_abs() as u8);
                    } else {
                        *out = std::mem::take(out).w(&[step]);
                    }
                };
                coordinate(&mut xs, x - before.0, 2, 16);
                coordinate(&mut ys, y - before.1, 4, 32);
                before = (x, y);
                flags.push(flag);
            }
            let mut packed = Vec::new();
            for run in flags.chunk_by(|a, b| a == b) {
                match run.len() {
                    1 => packed.push(run[0]),
                    n => packed.extend([run[0] | 8, n as u8 - 1]),
                }
            }
            let start = glyphs.w(&[ends.len() as i32, 0, 0, 0, 0]).w(&ends);
            start.w(&[2]).b(&[0, 0]).b(&packed).b(&xs.0).b(&ys.0)
        };
        if glyphs.len() % 2 == 1 {
            glyphs.0.push(0);
        }
        places.push(glyphs.len() / 2);
    }
    let loca = places.iter().fold(Bytes::default(), |b, &p| b.w(&[p as i32]));

    // each character has a segment of its own, every third one through the array of glyphs
    let mut map: Vec<(i32, i32)> = characters.iter().zip(1..).map(|(&c, g)| (c as i32, g)).collect();
    map.sort_unstable();
    let segments = map.len() as i32 + 1;
    let last = [0xFFFF];
    let codes: Vec<i32> = map.iter().map(|m| m.0).chain(last).collect();
    let by_array = |i: usize| i.is_multiple_of(3);
    let deltas = map
        .iter()
        .enumerate()
        .map(|(i, m)| if by_array(i) { -3 } else { m.1 - m.0 });
    let deltas: Vec<i32> = deltas.chain([1]).collect();
    let mut array = Vec::new();
    let mut ranges = Vec::new();
    for (i, m) in map.iter().enumerate() {
        ranges.push(if by_array(i) {
            2 * (segments - i as i32 + array.len() as i32)
        } else {
            0
        });
        if by_array(i) {
            array.push(m.1 + 3);
        }
    }
    ranges.push(0);
    let subtable = Bytes::default().w(&[4, 0, 0, 2 * segments, 0, 0, 0]);
    let subtable = subtable.w(&codes).w(&[0]).w(&codes).w(&deltas).w(&ranges).w(&array);
    let cmap = Bytes::default().w(&[0, 1, 3, 1]).l(&[12]).b(&subtable.0);

    let pairs: Vec<i32> = (0..400)
        .flat_map(|i| [1 + i % count, 1 + (i * 13 + i / count * 5) % count, i * 11 % 120 - 80])
        .collect();
    let kern = Bytes::default()
        .w(&[0, 1, 0, 14 + 2 * pairs.len() as i32, 1, 400, 0, 0, 0])
        .w(&pairs);
    let mut tables = common("Invented Serif", cmap);
    tables.extend([(b"loca", loca), (b"glyf", glyphs), (b"kern", kern)]);
    font_file(0x10000, &tables)
}

/// A number of a charstring.
fn number(v: i32) -> Vec<u8> {
    match v {
        -107..=107 => vec![(v + 139) as u8],
        108..=1131 => vec![((v - 108) / 256 + 247) as u8, ((v - 108) % 256) as u8],
        -1131..=-108 => vec![((-v - 108) / 256 + 251) as u8, ((-v - 108) % 256) as u8],
        _ => [vec![28], (v as i16).to_be_bytes().to_vec()].concat(),
    }
}

fn index(items: &[Vec<u8>]) -> Bytes {
    if items.is_empty() {
        return Bytes::default().w(&[0]);
    }
    let mut offsets = vec![1];
    for item in items {
        offsets.push(offsets[offsets.len() - 1] + item.len() as i32);
    }
    Bytes::default()
        .w(&[items.len() as i32])
        .b(&[2])
        .w(&offsets)
        .b(&items.concat())
}

/// PostScript: every operator of moves, lines and curves, flex, subroutines, hints and arithmetic; a map of format 12; kerning
/// in GPOS by pairs, by classes and behind an extension.
fn post_script() -> Vec<u8> {
    let characters = characters();
    let count = characters.len() as i32;
    let code = |numbers: &[i32], operator: &[u8]| -> Vec<u8> {
        numbers
            .iter()
            .flat_map(|&v| number(v))
            .chain(operator.iter().copied())
            .collect()
    };
    let glyph = |g: i32| -> Vec<u8> {
        if g == 0 || characters[g as usize - 1] == ' ' {
            return vec![14];
        }
        let (w, h) = (180 + g * 41 % 200, 300 + g * 59 % 350);
        let (a, b) = (30 + g % 40, 20 + g * 3 % 50);
        let mut parts = vec![code(&[50, 20, 30, 40, 60], &[18]), code(&[10, 20], &[19, 0b1010_0000])];
        parts.push(code(&[60 + g % 30, -(g % 90)], &[21]));
        parts.push(match g % 9 {
            0 => [code(&[w, h, -w], &[6]), code(&[a, -b, -a, -h / 3], &[5])].concat(),
            1 => code(&[w, a, b, h, -a, -b, -w, -a, -b, -h / 2, a, b], &[8]),
            2 => [code(&[w, a, b, h / 2], &[31]), code(&[h / 2, -a, -b, -w, 25], &[30])].concat(),
            3 => [
                code(&[7, w / 2, a, b, w / 2], &[27]),
                code(&[9, h / 2, -a, b, h / 3], &[26]),
            ]
            .concat(),
            4 => code(&[w, 0, 0, h, -a, b, -b, a, -w / 2, -b, -a, -h / 3], &[24]),
            5 => code(&[w, 0, -a, h, -b, a, -a, b, -w / 2, -b], &[25]),
            6 => [
                code(&[w / 2, h], &[5]),
                code(&[w / 4, 0, a, 5, b, 9, a, -9, b, -5, w / 5, 0, 50], &[12, 35]),
            ]
            .concat(),
            7 => [
                code(&[h, w / 3], &[7]),
                code(&[a, b, 12, w / 4, b, a, a], &[12, 34]),
                code(&[a, 3, b, 8, 20, 20, b, -8, a], &[12, 36]),
            ]
            .concat(),
            _ => [
                code(&[w, h / 2], &[6]),
                code(&[-a, 5, -b, 9, -a, 4, -b, -6, -a, -9, -30], &[12, 37]),
                // 3 · (100 / 2 − 20) − 60 = 30 by arithmetic
                code(&[100, 2], &[12, 12]),
                code(&[20], &[12, 11]),
                code(&[3], &[12, 24]),
                code(&[60], &[12, 11]),
                code(&[], &[12, 14, 12, 9]),
                code(&[], &[7]),
            ]
            .concat(),
        });
        if g % 4 == 1 {
            // the counter of the shape from the local and the global subroutine (numbers less the bias of 107)
            parts.push(code(&[-w / 2, -h / 3], &[21]));
            parts.push(code(&[-107], &[if g % 8 == 1 { 10 } else { 29 }]));
        }
        parts.push(vec![14]);
        parts.concat()
    };
    let subroutine = |v: i32| vec![[code(&[v, 40, 30, 60], &[31]), code(&[-v, -20], &[5, 11])].concat()];
    let glyphs = index(&(0..=count).map(glyph).collect::<Vec<_>>());
    let private = [&[29][..], &8i32.to_be_bytes()[..], &[19, 139, 20]].concat();
    let start = Bytes::default().b(&[1, 0, 4, 2]).b(&index(&[b"Invented".to_vec()]).0);
    let rest = Bytes::default().w(&[0]).b(&index(&subroutine(55)).0);
    let top = |glyphs: usize, private_at: usize| -> Bytes {
        let long = |v: usize| [&[29][..], &(v as i32).to_be_bytes()[..]].concat();
        index(&[[long(glyphs), vec![17], long(private.len()), long(private_at), vec![18]].concat()])
    };
    let at = start.len() + top(0, 0).len() + rest.len();
    let cff = start.b(&top(at, at + glyphs.len()).0).b(&rest.0).b(&glyphs.0);
    let cff = cff.b(&private).b(&index(&subroutine(70)).0);

    let mut map: Vec<(usize, usize)> = characters.iter().zip(1..).map(|(&c, g)| (c as usize, g)).collect();
    map.sort_unstable();
    let cmap = Bytes::default()
        .w(&[0, 1, 3, 10])
        .l(&[12])
        .w(&[12, 0])
        .l(&[0, 0, map.len()]);
    let cmap = map.iter().fold(cmap, |b, &(c, g)| b.l(&[c, c, g]));

    // pairs of the first forty glyphs, then classes for the others
    let sets: Vec<Bytes> = (1..=40)
        .map(|g| {
            let seconds = (g..count).step_by(9);
            let pairs: Vec<i32> = seconds.clone().flat_map(|s| [s, 4, g * s % 90 - 60]).collect();
            Bytes::default().w(&[seconds.count() as i32]).w(&pairs)
        })
        .collect();
    let mut offsets = Vec::new();
    let mut end = 10 + 2 * 40;
    for set in &sets {
        offsets.push(end);
        end += set.len() as i32;
    }
    // each value has a placement before the advance: format 5; the second glyph has none
    let sets: Vec<u8> = sets.iter().flat_map(|s| s.0.clone()).collect();
    let single = Bytes::default()
        .w(&[1, end, 5, 0, 40])
        .w(&offsets)
        .b(&sets)
        .w(&[2, 1, 1, 40, 0]);
    let classes: Vec<i32> = (0..12).flat_map(|i| [i * 17 % 70 - 50]).collect();
    let coverage = 16 + 2 * 12;
    let class1 = coverage + 10;
    let class2 = class1 + 4 + 6 * 2;
    let double = Bytes::default()
        .w(&[2, coverage, 4, 0, class1, class2, 3, 4])
        .w(&classes)
        .w(&[2, 1, 41, count, 0])
        .w(&[2, 2, 41, 70, 1, 71, 110, 2])
        .w(&[1, 1, 60])
        .w(&(0..60).map(|i| i % 4).collect::<Vec<_>>());
    let lookups = Bytes::default().w(&[2, 6, 14]).w(&[2, 0, 1, 22]).w(&[9, 0, 1, 8]);
    let lookups = lookups.w(&[1, 2]).l(&[8 + single.len()]).b(&single.0).b(&double.0);
    let features = Bytes::default().w(&[1]).b(b"kern").w(&[8, 0, 2, 0, 1]);
    let gpos = Bytes::default()
        .w(&[1, 0, 10, 10, 10 + features.len() as i32])
        .b(&features.0)
        .b(&lookups.0);
    let mut tables = common("Invented Script", cmap);
    tables.extend([(b"CFF ", cff), (b"GPOS", gpos)]);
    font_file(0x4F54_544F, &tables)
}

fn invented() -> Vec<FontFace> {
    let face = |bytes: Vec<u8>, name: &str| FontFace::parse(&bytes.into(), Path::new(name)).remove(0);
    vec![face(post_script(), "invented.otf"), face(true_type(), "invented.ttf")]
}

#[test]
#[ignore = "writes the fonts for the C# side"]
fn write_fonts() {
    std::fs::create_dir_all(testdata()).unwrap();
    std::fs::write(testdata().join("invented.ttf"), true_type()).unwrap();
    std::fs::write(testdata().join("invented.otf"), post_script()).unwrap();
}

#[test]
fn fonts_are_read() {
    let reader = Reader::default();
    for face in invented() {
        assert!(face.covers(reader.charset()), "{}", face.name());
        assert_eq!(
            (face.units_per_em(), face.ascender(), face.descender()),
            (1000, 780, -240)
        );
        let glyphs: Vec<u16> = reader.charset().iter().map(|&c| face.glyph(c)).collect();
        assert_eq!(
            glyphs,
            (1..=reader.charset().len() as u16).collect::<Vec<_>>(),
            "{}",
            face.name()
        );
        assert_eq!(face.glyph('ж'), 0);
        let kerned = glyphs
            .iter()
            .filter(|&&g| (1..100).any(|h| face.kerning(g, h) != 0))
            .count();
        assert!(kerned > 100, "{}: {kerned}", face.name());
    }
    let found = find_fonts(&[testdata()], &reader, &["serif"]);
    assert_eq!(
        found.iter().map(FontFace::name).collect::<Vec<_>>(),
        ["Invented Script"]
    );
}

/// The short record of a line, as `examples/draw.rs` and `tools/native/draw` write it.
fn record(artist: &LineArtist, seed: i32, count: usize) -> String {
    let sentences = Sentences::default();
    let mut texts = LineTexts::new(artist.reader(), &sentences, seed * 131);
    let mut random = Random::new(seed * 7919);
    let mut desk = Desk::default();
    let mut record = String::new();
    for i in 0..count {
        let text = texts.next_line(LONGEST);
        let line = artist.line(&text, &mut random, WIDEST, &mut desk);
        let text: String = text.iter().collect();
        record += &match line {
            Some(line) => format!("{i}\t{}\t{:016x}\t{text}\n", line.width, line.sum()),
            None => format!("{i}\t-\t-\t{text}\n"),
        };
    }
    record
}

#[test]
fn the_same_lines_as_in_csharp() {
    let known = std::fs::read_to_string(testdata().join("lines.txt")).unwrap();
    let count = if cfg!(debug_assertions) {
        40
    } else {
        known.lines().count()
    };
    assert!(count >= 40);
    for path in KernelPath::available() {
        let artist = LineArtist::new(invented(), Reader::default(), path).unwrap();
        for (ours, theirs) in record(&artist, 1, count).lines().zip(known.lines()) {
            assert_eq!(ours, theirs, "{}", path.name());
        }
    }
}

#[test]
fn threads_change_nothing() {
    let artist = LineArtist::new(invented(), Reader::default(), KernelPath::preferred()).unwrap();
    let mut sentences = Sentences::default();
    sentences.add(
        artist.reader(),
        Language::Slovak,
        ["Vymyslená veta – o ničom.", "Ďalšia veta s dĺžňami: ĺ, ŕ, ó!"],
    );
    let alone = artist.lines(&sentences, 7, 100, 24);
    assert_eq!(alone.len(), 24);
    for threads in [2, 3, 5] {
        let together = team::with_team(threads, || artist.lines(&sentences, 7, 100, 24));
        assert!(alone == together, "{threads} threads");
    }
    let later = artist.lines(&sentences, 7, 119, 5);
    assert!(later == alone[19..24], "a line depends on its number only");
    assert!(artist.lines(&sentences, 8, 100, 5) != alone[..5]);
    for line in &alone {
        assert_eq!(line.ink.len(), 32 * line.width);
        assert!(line.ink.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(line.labels.len(), line.text.chars().count());
        assert!(
            line.ink.iter().filter(|&&v| v > 0.4).count() > 20,
            "something is written: {}",
            line.text
        );
    }
}

#[test]
fn areas_are_exact() {
    // a triangle and its mirror image cut in many rows, right of the edge of a pixel
    let place = |x: f32, y: f32| outline::Point {
        x,
        y,
        kind: outline::Kind::On,
    };
    let triangle = Outline::new(&[vec![place(0.0, 0.0), place(40.0, 0.0), place(13.0, 29.0)]]);
    for path in KernelPath::available() {
        for (x, y) in [(10.0, 40.0), (10.3, 40.7), (0.0, 32.0), (30.0, 45.5)] {
            let (mut ink, mut sheet) = (Ink::default(), Sheet::default());
            ink.start(90, 60);
            ink.draw(Level::of(path), &triangle, x, y, 1.0);
            ink.set(Level::of(path), 4, 200.0, 0.0, &mut sheet);
            let dark: f64 = (0..sheet.height)
                .flat_map(|y| (0..sheet.width).map(move |x| (x, y)))
                .map(|(x, y)| 1.0 - f64::from(sheet.pixel(x, y)) / 200.0)
                .sum();
            assert!(
                (dark - 40.0 * 29.0 / 2.0).abs() < 0.01,
                "{} at {x}, {y}: {dark}",
                path.name()
            );
        }
    }
}

#[test]
fn enormous_letters_are_left_out() {
    // one unit per em: letters thousands of times larger than the size
    let mut bytes = true_type();
    let head = 12 + 16 * 9 + 18;
    assert_eq!(bytes[head..head + 2], 1000u16.to_be_bytes());
    bytes[head..head + 2].copy_from_slice(&1u16.to_be_bytes());
    let faces = FontFace::parse(&bytes.into(), Path::new("enormous"));
    let artist = LineArtist::new(faces, Reader::default(), KernelPath::preferred()).unwrap();
    let line = artist.line(&['a', 'b'], &mut Random::new(1), WIDEST, &mut Desk::default());
    assert!(line.is_none());
}

/// Damaged fonts are left out or drawn somehow, but nothing fails.
#[test]
fn damaged_fonts_do_no_harm() {
    let reader = Reader::default();
    let mut random = Random::new(3);
    let sentences = Sentences::default();
    let mut read = 0;
    let rounds = if cfg!(debug_assertions) { 60 } else { 600 };
    for font in [true_type(), post_script()] {
        for round in 0..rounds {
            let mut bytes = font.clone();
            if round % 8 == 0 {
                bytes.truncate(random.below(bytes.len()));
            }
            for _ in 0..random.between(1, 40) {
                // half of the damage goes to the tables at the start
                let end = if random.chance(0.5) {
                    bytes.len().min(2000)
                } else {
                    bytes.len()
                };
                if end > 12 {
                    let at = 12 + random.below(end - 12);
                    bytes[at] = random.between(0, 256) as u8;
                }
            }
            let faces = FontFace::parse(&Arc::from(bytes), Path::new("damaged"));
            for face in &faces {
                reader.charset().iter().for_each(|&c| drop(face.outline(face.glyph(c))));
            }
            if let Some(artist) = LineArtist::new(faces, reader.clone(), KernelPath::preferred()) {
                read += 1;
                let mut texts = LineTexts::new(&reader, &sentences, round);
                let mut desk = Desk::default();
                for _ in 0..3 {
                    artist.line(&texts.next_line(LONGEST), &mut random, WIDEST, &mut desk);
                }
            }
        }
    }
    assert!(read > rounds / 4, "{read}");
}

#[test]
fn unusual_texts() {
    let artist = LineArtist::new(invented(), Reader::default(), KernelPath::preferred()).unwrap();
    let mut desk = Desk::default();
    let mut random = Random::new(5);
    for text in ["", " ", "a", "ж", "aжb", "WWWWWWWWWW", "   .   "] {
        let text: Vec<char> = text.chars().collect();
        for _ in 0..50 {
            let line = artist.line(&text, &mut random, WIDEST, &mut desk);
            assert!(
                line.is_none() || !text.contains(&'ж'),
                "a character the reader does not know"
            );
        }
    }
}

#[test]
fn texts_are_clean() {
    let reader = Reader::default();
    let clean = |text: &str| reader.clean(text.chars()).iter().collect::<String>();
    assert_eq!(clean("  a\u{a0}\u{2009} b−c\u{ad}d «x» ж  "), "a b-cd „x“");
    let sentences = Sentences::default();
    let mut texts = LineTexts::new(&reader, &sentences, 1);
    for _ in 0..2000 {
        let text = texts.next_line(30);
        assert!((1..=30).contains(&text.len()));
        assert_eq!(reader.clean(text.iter().copied()), text);
    }
}

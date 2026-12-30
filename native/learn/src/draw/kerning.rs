//! Kerning of the table GPOS, as `GposKerning.cs`: the lookups of the feature "kern" for pairs of glyphs, by single pairs
//! (format 1) or by classes of glyphs (format 2), also behind extension lookups. Only the advance of the first glyph.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use super::font::Reader;

/// The subtables that hold pairs, in their order.
pub(super) struct Gpos(Vec<usize>);

/// The glyph's place among `count` sorted records of `size` bytes that begin with a glyph.
fn find(r: Reader, records: usize, count: usize, size: usize, glyph: u16) -> Option<Option<usize>> {
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = (low + high - 1) / 2;
        match r.u16(records + middle * size)?.cmp(&glyph) {
            Ordering::Equal => return Some(Some(middle)),
            Ordering::Less => low = middle + 1,
            Ordering::Greater => high = middle,
        }
    }
    Some(None)
}

impl Gpos {
    pub fn read(r: Reader, gpos: usize) -> Option<Self> {
        let features = gpos + r.word(gpos + 6)?;
        let lookups = gpos + r.word(gpos + 8)?;
        let mut indices = BTreeSet::new();
        for record in (0..r.word(features)?).map(|f| features + 2 + 6 * f) {
            if r.0.get(record..record + 4)? == b"kern" {
                let feature = features + r.word(record + 4)?;
                for i in 0..r.word(feature + 2)? {
                    indices.insert(r.word(feature + 4 + 2 * i)?);
                }
            }
        }
        let count = r.word(lookups)?;
        let mut subtables = Vec::new();
        for index in indices.into_iter().take_while(|&i| i < count) {
            let lookup = lookups + r.word(lookups + 2 + 2 * index)?;
            let kind = r.u16(lookup)?;
            for s in 0..r.word(lookup + 4)? {
                let subtable = lookup + r.word(lookup + 6 + 2 * s)?;
                if kind == 9 && r.u16(subtable + 2)? == 2 {
                    subtables.push(subtable + r.long(subtable + 4)?);
                } else if kind == 2 {
                    subtables.push(subtable);
                }
            }
        }
        (!subtables.is_empty()).then_some(Self(subtables))
    }

    /// The kerning of the first subtable that has the pair; `None` also when the table is damaged.
    pub fn kerning(&self, r: Reader, left: u16, right: u16) -> Option<i16> {
        for &table in &self.0 {
            let Some(place) = coverage(r, table + r.word(table + 2)?, left)? else {
                continue;
            };
            // the values of the first glyph come before those of the second, each set bit of a format is one number
            let (first, second) = (r.u16(table + 4)?, r.u16(table + 6)?);
            let size = |format: u16| 2 * (format & 0xFF).count_ones() as usize;
            match r.u16(table)? {
                1 if place < r.word(table + 8)? => {
                    let set = table + r.word(table + 10 + 2 * place)?;
                    let record = 2 + size(first) + size(second);
                    if let Some(pair) = find(r, set + 2, r.word(set)?, record, right)? {
                        return advance(r, set + 2 + pair * record + 2, first);
                    }
                }
                2 => {
                    let left = class(r, table + r.word(table + 8)?, left)?;
                    let right = class(r, table + r.word(table + 10)?, right)?;
                    let (rows, columns) = (r.word(table + 12)?, r.word(table + 14)?);
                    if left < rows && right < columns {
                        let record = table + 16 + (left * columns + right) * (size(first) + size(second));
                        return advance(r, record, first);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

/// The advance in a record: the third of its possible numbers, after both placements.
fn advance(r: Reader, record: usize, format: u16) -> Option<i16> {
    match format & 4 {
        0 => Some(0),
        _ => r.i16(record + 2 * (format & 3).count_ones() as usize),
    }
}

/// The place of a glyph in a coverage table. The outer `None`: the table is damaged.
fn coverage(r: Reader, table: usize, glyph: u16) -> Option<Option<usize>> {
    let count = r.word(table + 2)?;
    if r.u16(table)? == 1 {
        return find(r, table + 4, count, 2, glyph);
    }
    for range in (0..count).map(|i| table + 4 + 6 * i) {
        let start = r.u16(range)?;
        if (start..=r.u16(range + 2)?).contains(&glyph) {
            return Some(Some(r.word(range + 4)? + usize::from(glyph - start)));
        }
    }
    Some(None)
}

/// The class of a glyph, 0 when the table does not name it.
fn class(r: Reader, table: usize, glyph: u16) -> Option<usize> {
    if r.u16(table)? == 1 {
        let (start, count) = (r.u16(table + 2)?, r.word(table + 4)?);
        return match glyph.checked_sub(start).map(usize::from) {
            Some(i) if i < count => r.word(table + 6 + 2 * i),
            _ => Some(0),
        };
    }
    for range in (0..r.word(table + 2)?).map(|i| table + 4 + 6 * i) {
        if (r.u16(range)?..=r.u16(range + 2)?).contains(&glyph) {
            return r.word(range + 4);
        }
    }
    Some(0)
}

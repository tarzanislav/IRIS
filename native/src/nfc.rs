//! Unicode normalization to composed characters (NFC, UAX #15): "é" written as "e" and an accent is the same sentence for
//! the translation memory. Own code over a table generated from the Unicode data (`nfc_data`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use super::nfc_data::{CLASSES, PAIRS};

// Hangul syllables are composed by arithmetic
const S: u32 = 0xAC00;
const L: u32 = 0x1100;
const V: u32 = 0x1161;
const T: u32 = 0x11A7;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const S_COUNT: u32 = 19 * V_COUNT * T_COUNT;

/// The text in the form NFC.
pub fn nfc(text: &str) -> Cow<'_, str> {
    // no character below the first combining one changes – the usual case
    if text.chars().all(|c| c < '\u{300}') {
        return Cow::Borrowed(text);
    }
    let mut chars: Vec<(u32, u8)> = Vec::with_capacity(text.len());
    text.chars().for_each(|c| decompose(u32::from(c), &mut chars));
    // marks after a character in the order of their classes
    for run in chars.chunk_by_mut(|a, b| a.1 != 0 && b.1 != 0) {
        run.sort_by_key(|&(_, class)| class);
    }
    compose(&mut chars);
    Cow::Owned(chars.into_iter().filter_map(|(c, _)| char::from_u32(c)).collect())
}

fn decompose(c: u32, out: &mut Vec<(u32, u8)>) {
    if (S..S + S_COUNT).contains(&c) {
        let i = c - S;
        out.push((L + i / (V_COUNT * T_COUNT), 0));
        out.push((V + i % (V_COUNT * T_COUNT) / T_COUNT, 0));
        if !i.is_multiple_of(T_COUNT) {
            out.push((T + i % T_COUNT, 0));
        }
        return;
    }
    match PAIRS.binary_search_by_key(&c, |p| p.0) {
        Ok(i) => {
            decompose(PAIRS[i].1, out);
            if PAIRS[i].2 != 0 {
                decompose(PAIRS[i].2, out);
            }
        }
        Err(_) => out.push((c, class(c))),
    }
}

fn class(c: u32) -> u8 {
    match CLASSES.partition_point(|r| r.1 < c) {
        i if i < CLASSES.len() && CLASSES[i].0 <= c => CLASSES[i].2,
        _ => 0,
    }
}

/// Joins each character with the last starter before it, unless a mark of the same or a higher class (or another starter)
/// stands between them.
fn compose(chars: &mut Vec<(u32, u8)>) {
    let mut starter: Option<usize> = None;
    let mut kept = 0;
    for i in 0..chars.len() {
        let (c, class) = chars[i];
        if let Some(s) = starter {
            let is_free = kept == s + 1 || (chars[kept - 1].1 != 0 && chars[kept - 1].1 < class);
            if let Some(joined) = is_free.then(|| join(chars[s].0, c)).flatten() {
                chars[s].0 = joined;
                continue;
            }
        }
        if class == 0 {
            starter = Some(kept);
        }
        chars[kept] = (c, class);
        kept += 1;
    }
    chars.truncate(kept);
}

fn join(a: u32, b: u32) -> Option<u32> {
    if (L..L + 19).contains(&a) && (V..V + V_COUNT).contains(&b) {
        return Some(S + ((a - L) * V_COUNT + (b - V)) * T_COUNT);
    }
    if (S..S + S_COUNT).contains(&a) && (a - S).is_multiple_of(T_COUNT) && (T + 1..T + T_COUNT).contains(&b) {
        return Some(a + (b - T));
    }
    static JOINED: OnceLock<HashMap<(u32, u32), u32>> = OnceLock::new();
    let joined = JOINED.get_or_init(|| PAIRS.iter().filter(|p| p.3).map(|p| ((p.1, p.2), p.0)).collect());
    joined.get(&(a, b)).copied()
}

#[cfg(test)]
mod tests {
    use super::nfc;

    #[test]
    fn composes_as_the_standard() {
        for (text, composed) in [
            ("Cafe\u{301} dnes", "Café dnes"),
            ("s\u{30C}\u{323}", "ṣ\u{30C}"),
            ("s\u{323}\u{30C}", "ṣ\u{30C}"),
            ("и\u{306} е\u{308}", "й ё"),
            ("\u{212B}", "Å"),
            ("\u{1112}\u{1161}\u{11AB}", "한"),
            ("\u{AC00}\u{11A8}", "각"),
            ("\u{958}", "\u{915}\u{93C}"), // an exclusion is only taken apart
            ("\u{301}a", "\u{301}a"),
            ("a\u{5B0}\u{301}", "á\u{5B0}"), // a mark of a lower class does not stand in the way
            ("\u{1100}\u{1161}x", "가x"),
            ("žluťoučký kůň", "žluťoučký kůň"),
            ("", ""),
        ] {
            let result = nfc(text);
            assert_eq!(result, composed, "{text:?}");
            assert_eq!(nfc(&result), result, "twice is as once");
        }
    }
}

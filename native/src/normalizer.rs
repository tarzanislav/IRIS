//! Normalization of text as the SentencePiece model describes it: replacement rules compiled into a double-array trie
//! (e.g. the NFKC of `nmt_nfkc`), removal of leading, trailing and repeated spaces, a space in front and spaces written
//! as "▁". Works on UTF-8 bytes exactly as SentencePiece (and `Normalizer.cs`), so the same text gives the same pieces.

use crate::error::Error;

use super::sentencepiece::{PieceKind, SpmModel};

/// "▁" (U+2581) – how SentencePiece writes a space.
pub(super) const SPACE: &str = "\u{2581}";

/// The replacement character U+FFFD in UTF-8 (for bytes that are not valid UTF-8).
const REPLACEMENT: &[u8] = &[0xEF, 0xBF, 0xBD];

pub(super) struct Normalizer {
    trie: Vec<u32>,
    replacements: Vec<u8>,
    add_prefix_space: bool,
    remove_spaces: bool,
    escape_spaces: bool,
    space_as_suffix: bool,
    /// User-defined pieces are never normalized (longest first).
    user_defined: Vec<Vec<u8>>,
}

impl Normalizer {
    pub(super) fn new(model: &SpmModel) -> Result<Self, Error> {
        let (trie, replacements) = unpack_rules(&model.rules)?;
        let mut user_defined: Vec<Vec<u8>> = model
            .pieces
            .iter()
            .filter(|k| k.kind == PieceKind::UserDefined && !k.text.is_empty())
            .map(|k| k.text.as_bytes().to_vec())
            .collect();
        // a stable sort: pieces of the same length keep the order of the model (as OrderByDescending in C#)
        user_defined.sort_by_key(|k| std::cmp::Reverse(k.len()));
        Ok(Self {
            trie,
            replacements,
            add_prefix_space: model.add_prefix_space,
            remove_spaces: model.remove_spaces,
            escape_spaces: model.escape_spaces,
            space_as_suffix: model.space_as_suffix,
            user_defined,
        })
    }

    /// The normalized text (UTF-8).
    pub(super) fn normalize(&self, mut input: &[u8]) -> Vec<u8> {
        let mut output = Vec::with_capacity(input.len() + 8);
        if input.is_empty() {
            return output;
        }

        // leading spaces
        if self.remove_spaces {
            while !input.is_empty() {
                let (chunk, consumed) = self.prefix(input);
                if chunk != b" " {
                    break;
                }
                input = &input[consumed..];
            }
        }
        if input.is_empty() {
            return output;
        }

        if !self.space_as_suffix && self.add_prefix_space {
            self.add_space(&mut output);
        }

        let mut previous_space = self.remove_spaces;
        while !input.is_empty() {
            let (chunk, consumed) = self.prefix(input);
            let mut chunk = chunk;
            while previous_space && chunk.first() == Some(&b' ') {
                chunk = &chunk[1..];
            }
            if let Some(&last) = chunk.last() {
                for &b in chunk {
                    if self.escape_spaces && b == b' ' {
                        output.extend_from_slice(SPACE.as_bytes());
                    } else {
                        output.push(b);
                    }
                }
                previous_space = last == b' ';
            }
            input = &input[consumed..];
            if !self.remove_spaces {
                previous_space = false;
            }
        }

        // trailing spaces
        if self.remove_spaces {
            let space: &[u8] = if self.escape_spaces { SPACE.as_bytes() } else { b" " };
            while output.ends_with(space) {
                output.truncate(output.len() - space.len());
            }
        }

        if self.space_as_suffix && self.add_prefix_space {
            self.add_space(&mut output);
        }
        output
    }

    fn add_space(&self, output: &mut Vec<u8>) {
        if self.escape_spaces {
            output.extend_from_slice(SPACE.as_bytes());
        } else {
            output.push(b' ');
        }
    }

    /// The replacement of the longest rule the input starts with, or its first character as it is; and how many bytes it takes.
    fn prefix<'a>(&'a self, input: &'a [u8]) -> (&'a [u8], usize) {
        for piece in &self.user_defined {
            if input.starts_with(piece) {
                return (piece, piece.len());
            }
        }

        let (length, value) = self.longest_rule(input);
        if length > 0 {
            let rest = self.replacements.get(value..).unwrap_or(&[]);
            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            return (&rest[..end], length);
        }

        match utf8_length(input) {
            0 => (REPLACEMENT, 1),
            n => (&input[..n], n),
        }
    }

    /// The longest key of the trie the input starts with: its length in bytes and its value (offset of the replacement).
    fn longest_rule(&self, key: &[u8]) -> (usize, usize) {
        let Some(&root) = self.trie.first() else {
            return (0, 0);
        };
        let (mut longest, mut value) = (0, 0);
        let mut node = offset(root) as usize;
        for (i, &b) in key.iter().enumerate() {
            node ^= b as usize;
            let Some(&unit) = self.trie.get(node) else {
                break;
            };
            if (unit & ((1 << 31) | 0xFF)) != u32::from(b) {
                break;
            }
            node ^= offset(unit) as usize;
            if (unit >> 8) & 1 != 0 {
                // damaged rules (a value outside the array) are not read further
                let Some(&v) = self.trie.get(node) else {
                    break;
                };
                longest = i + 1;
                value = (v & 0x7FFF_FFFF) as usize;
            }
        }
        (longest, value)
    }
}

fn offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

/// Length of the valid UTF-8 character at the start, 0 when the bytes are not valid UTF-8 (overlong forms, UTF-16
/// surrogates and values above U+10FFFF included).
pub(super) fn utf8_length(s: &[u8]) -> usize {
    let Some(&b) = s.first() else {
        return 0;
    };
    let length = if b < 0x80 {
        1
    } else if b & 0xE0 == 0xC0 {
        2
    } else if b & 0xF0 == 0xE0 {
        3
    } else if b & 0xF8 == 0xF0 {
        4
    } else {
        0
    };
    if length == 0 || length > s.len() || s[1..length].iter().any(|&c| c & 0xC0 != 0x80) {
        return 0;
    }
    let c = |i: usize| u32::from(s[i] & 0x3F);
    let b = u32::from(b);
    let valid = match length {
        1 => true,
        2 => (((b & 0x1F) << 6) | c(1)) >= 0x80,
        3 => {
            let r = ((b & 0x0F) << 12) | (c(1) << 6) | c(2);
            r >= 0x800 && !(0xD800..=0xDFFF).contains(&r)
        }
        _ => (0x10000..=0x10FFFF).contains(&(((b & 0x07) << 18) | (c(1) << 12) | (c(2) << 6) | c(3))),
    };
    if valid {
        length
    } else {
        0
    }
}

/// The blob of rules: size of the trie in bytes (little endian), the trie, then replacements separated by zero bytes.
fn unpack_rules(blob: &[u8]) -> Result<(Vec<u32>, Vec<u8>), Error> {
    if blob.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let error = || Error::Format("SentencePiece: damaged normalization rules".into());
    let header: [u8; 4] = blob.get(..4).ok_or_else(error)?.try_into().map_err(|_| error())?;
    let size = u32::from_le_bytes(header) as usize;
    if !size.is_multiple_of(4) || size > blob.len() - 4 {
        return Err(error());
    }
    let trie = blob[4..4 + size]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    Ok((trie, blob[4 + size..].to_vec()))
}

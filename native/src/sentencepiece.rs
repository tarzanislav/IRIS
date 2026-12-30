//! SentencePiece: the model (a `.model` file, in an `.iris` file the blobs `source.spm` and `target.spm`) and the unigram
//! tokenizer – the most probable split of the normalized text (Viterbi), unknown characters as the unknown piece (a run
//! joined into one) or as byte pieces when the model has a byte fallback – and joining pieces back into text. Gives the
//! same pieces as SentencePiece.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use crate::error::Error;

use super::normalizer::{utf8_length, Normalizer, SPACE};
use super::Id;

/// Kinds of pieces of a SentencePiece model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
    /// A number SentencePiece does not know (behaves as none of the kinds above).
    Other(i32),
}

impl PieceKind {
    fn from_number(number: i32) -> Self {
        match number {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            n => Self::Other(n),
        }
    }
}

/// A piece of the vocabulary: text, score (log-probability of a unigram) and kind.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    pub kind: PieceKind,
}

/// A SentencePiece model – pieces, algorithm and normalization; only what the tokenizer needs.
#[derive(Debug, Clone)]
pub struct SpmModel {
    pub pieces: Vec<Piece>,
    /// 1 unigram, 2 BPE, 3 words, 4 characters (the tokenizer knows unigram only).
    pub model_type: i32,
    /// `byte_fallback`: unknown characters as byte pieces `<0xNN>`.
    pub byte_fallback: bool,
    pub unk_id: i32,
    /// How the unknown piece is written when decoded (" ⁇ " by default).
    pub unknown_surface: String,
    /// Name of the normalization (information only, `rules` decide).
    pub normalization_name: String,
    /// Compiled normalization rules (`precompiled_charsmap`); empty = none.
    pub rules: Vec<u8>,
    /// `add_dummy_prefix`
    pub add_prefix_space: bool,
    /// `remove_extra_whitespaces`
    pub remove_spaces: bool,
    /// `escape_whitespaces` (a space as "▁")
    pub escape_spaces: bool,
    /// `treat_whitespace_as_suffix`
    pub space_as_suffix: bool,
}

impl SpmModel {
    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Reads a serialized `ModelProto` (own reading of protobuf, unknown fields are skipped).
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut model = SpmModel {
            pieces: Vec::new(),
            model_type: 1,
            byte_fallback: false,
            unk_id: 0,
            unknown_surface: " \u{2047} ".into(),
            normalization_name: "nmt_nfkc".into(),
            rules: Vec::new(),
            add_prefix_space: true,
            remove_spaces: true,
            escape_spaces: true,
            space_as_suffix: false,
        };
        let mut reader = Protobuf::new(data);
        while !reader.end() {
            match reader.label()? {
                (1, 2) => model.pieces.push(read_piece(reader.bytes()?)?),
                (2, 2) => {
                    let mut trainer = Protobuf::new(reader.bytes()?);
                    while !trainer.end() {
                        match trainer.label()? {
                            (3, 0) => model.model_type = trainer.varint()? as i32,
                            (24, 0) => model.space_as_suffix = trainer.varint()? != 0,
                            (35, 0) => model.byte_fallback = trainer.varint()? != 0,
                            (40, 0) => model.unk_id = trainer.varint()? as i32,
                            (44, 2) => model.unknown_surface = trainer.text()?,
                            (_, w) => trainer.skip_value(w)?,
                        }
                    }
                }
                (3, 2) => {
                    let mut norm = Protobuf::new(reader.bytes()?);
                    while !norm.end() {
                        match norm.label()? {
                            (1, 2) => model.normalization_name = norm.text()?,
                            (2, 2) => model.rules = norm.bytes()?.to_vec(),
                            (3, 0) => model.add_prefix_space = norm.varint()? != 0,
                            (4, 0) => model.remove_spaces = norm.varint()? != 0,
                            (5, 0) => model.escape_spaces = norm.varint()? != 0,
                            (_, w) => norm.skip_value(w)?,
                        }
                    }
                }
                (_, w) => reader.skip_value(w)?,
            }
        }
        if model.pieces.is_empty() {
            return Err(Error::Format("the SentencePiece model has no pieces".into()));
        }
        Ok(model)
    }
}

fn read_piece(data: &[u8]) -> Result<Piece, Error> {
    let mut reader = Protobuf::new(data);
    let mut piece = Piece {
        text: String::new(),
        score: 0.0,
        kind: PieceKind::Normal,
    };
    while !reader.end() {
        match reader.label()? {
            (1, 2) => piece.text = reader.text()?,
            (2, 5) => piece.score = f32::from_le_bytes(reader.take_bytes(4)?.try_into().expect("4 bytes")),
            (3, 0) => piece.kind = PieceKind::from_number(reader.varint()? as i32),
            (_, w) => reader.skip_value(w)?,
        }
    }
    Ok(piece)
}

/// The smallest reader of protocol buffers – varints, fixed 32/64-bit values and length-delimited fields.
struct Protobuf<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Protobuf<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn end(&self) -> bool {
        self.position >= self.data.len()
    }

    /// The next field: its number and wire type (0 varint, 1 fixed64, 2 length-delimited, 5 fixed32).
    fn label(&mut self) -> Result<(i32, i32), Error> {
        let label = self.varint()?;
        Ok(((label >> 3) as i32, (label & 7) as i32))
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut value = 0u64;
        for offset in (0..64).step_by(7) {
            let Some(&b) = self.data.get(self.position) else {
                return Err(protobuf_error("varint past the end"));
            };
            self.position += 1;
            value |= u64::from(b & 0x7F) << offset;
            if b < 0x80 {
                return Ok(value);
            }
        }
        Err(protobuf_error("varint too long"))
    }

    fn bytes(&mut self) -> Result<&'a [u8], Error> {
        let length = self.varint()?;
        if length > (self.data.len() - self.position) as u64 {
            return Err(protobuf_error("field past the end"));
        }
        self.take_bytes(length as usize)
    }

    fn text(&mut self) -> Result<String, Error> {
        Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
    }

    fn skip_value(&mut self, kind: i32) -> Result<(), Error> {
        match kind {
            0 => self.varint().map(|_| ()),
            1 => self.take_bytes(8).map(|_| ()),
            2 => self.bytes().map(|_| ()),
            5 => self.take_bytes(4).map(|_| ()),
            _ => Err(protobuf_error(&format!("wire type {kind} is not supported"))),
        }
    }

    fn take_bytes(&mut self, length: usize) -> Result<&'a [u8], Error> {
        let chunk = self
            .data
            .get(self.position..self.position.saturating_add(length))
            .ok_or_else(|| protobuf_error("value past the end"))?;
        self.position += length;
        Ok(chunk)
    }
}

fn protobuf_error(co: &str) -> Error {
    Error::Format(format!("SentencePiece model (protobuf): {co}"))
}

/// A piece of split text: its text (normalized, "▁" for spaces) and its id in the SentencePiece model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenPiece {
    pub text: String,
    pub id: Id,
}

/// Penalty of the unknown piece (below the lowest score of the model), as in SentencePiece.
const UNKNOWN_PENALTY: f32 = 10.0;

/// The unigram tokenizer of a SentencePiece model.
pub struct SpmTokenizer {
    model: SpmModel,
    normalizer: Normalizer,
    /// Pieces to look for (normal, user-defined, unused); of the same text the first one.
    search: HashMap<Vec<u8>, Id>,
    /// All pieces by text (to decode texts of pieces).
    all: HashMap<String, Id>,
    bytes: HashMap<u8, Id>,
    max_bytes: usize,
    min_score: f32,
    max_score: f32,
    unk_id: Id,
}

impl SpmTokenizer {
    pub fn new(model: SpmModel) -> Result<Self, Error> {
        if model.model_type != 1 {
            return Err(Error::Unsupported(format!(
                "SentencePiece: only unigram models are supported (model type {})",
                model.model_type
            )));
        }
        let unk_id = Id::try_from(model.unk_id)
            .ok()
            .filter(|&id| (id as usize) < model.pieces.len())
            .ok_or_else(|| Error::Format("SentencePiece: the unknown piece is outside the vocabulary".into()))?;
        let normalizer = Normalizer::new(&model)?;
        let mut search = HashMap::new();
        let mut all = HashMap::new();
        let mut bytes = HashMap::new();
        let (mut max_bytes, mut min_score, mut max_score) = (0, f32::MAX, f32::MIN);
        for (id, piece) in model.pieces.iter().enumerate() {
            let id = id as Id;
            all.entry(piece.text.clone()).or_insert(id);
            match piece.kind {
                PieceKind::Normal | PieceKind::UserDefined | PieceKind::Unused => {
                    search.entry(piece.text.as_bytes().to_vec()).or_insert(id);
                    max_bytes = max_bytes.max(piece.text.len());
                }
                PieceKind::Byte => {
                    let units: Vec<u16> = piece.text.encode_utf16().collect();
                    if units.len() == 6 && piece.text.starts_with("<0x") {
                        let byte = piece_byte(&units[3..5])
                            .ok_or_else(|| Error::Format(format!("SentencePiece: bad byte piece {}", piece.text)))?;
                        bytes.insert(byte, id);
                    }
                }
                _ => {}
            }
            if piece.kind == PieceKind::Normal {
                min_score = min_score.min(piece.score);
                max_score = max_score.max(piece.score);
            }
        }
        Ok(Self {
            model,
            normalizer,
            search,
            all,
            bytes,
            max_bytes,
            min_score,
            max_score,
            unk_id,
        })
    }

    pub fn model(&self) -> &SpmModel {
        &self.model
    }

    pub fn unk_id(&self) -> Id {
        self.unk_id
    }

    /// Pieces of a text.
    pub fn encode(&self, text: &str) -> Vec<TokenPiece> {
        let normalized = self.normalizer.normalize(text.as_bytes());
        let path = self.viterbi(&normalized);
        let byte_fallback = self.model.byte_fallback && self.bytes.len() == 256;
        let mut result: Vec<TokenPiece> = Vec::with_capacity(path.len());
        for (start, end, id) in path {
            let bytes = &normalized[start..end];
            if id == self.unk_id && byte_fallback {
                for b in bytes {
                    let id = self.bytes[b];
                    result.push(TokenPiece {
                        text: self.model.pieces[id as usize].text.clone(),
                        id,
                    });
                }
                continue;
            }
            let surface = String::from_utf8_lossy(bytes);
            match result.last_mut() {
                // a run of unknown characters is one piece
                Some(last) if id == self.unk_id && last.id == self.unk_id => last.text.push_str(&surface),
                _ => result.push(TokenPiece {
                    text: surface.into_owned(),
                    id,
                }),
            }
        }
        result
    }

    /// Text of piece ids as SentencePiece decodes it; an id outside the model is an error.
    pub fn decode_ids(&self, ids: &[Id]) -> Result<String, Error> {
        let mut pairs = Vec::with_capacity(ids.len());
        for &id in ids {
            let piece = self
                .model
                .pieces
                .get(id as usize)
                .ok_or_else(|| Error::Format(format!("SentencePiece: piece {id} is not in the model")))?;
            pairs.push((piece.text.as_str(), id));
        }
        Ok(self.decode_pairs(&pairs))
    }

    /// Text of piece texts (a piece the model does not know stays as it is written).
    pub fn decode_pieces(&self, pieces: &[&str]) -> String {
        let pairs: Vec<(&str, Id)> = pieces.iter().map(|&k| (k, self.piece_id(k))).collect();
        self.decode_pairs(&pairs)
    }

    /// Id of a piece; the id of the unknown piece when the model does not have it.
    pub fn piece_id(&self, piece: &str) -> Id {
        self.all.get(piece).copied().unwrap_or(self.unk_id)
    }

    /// Control pieces vanish, unknown ones show the unknown surface, byte pieces are joined into UTF-8, "▁" is a space and the
    /// space SentencePiece added in front of the text is taken away again.
    fn decode_pairs(&self, pieces: &[(&str, Id)]) -> String {
        let mut text = String::new();
        let mut bytes = Vec::new();
        let mut start = self.model.add_prefix_space && !self.model.space_as_suffix;
        for &(piece, id) in pieces {
            let in_model = &self.model.pieces[id as usize];
            if in_model.kind == PieceKind::Byte {
                if let Some(b) = byte_value(&in_model.text) {
                    bytes.push(b);
                    continue;
                }
            }
            if !bytes.is_empty() {
                text.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
                start = false;
            }
            let word: Cow<str> = match in_model.kind {
                PieceKind::Control => continue,
                PieceKind::Unknown if piece == in_model.text => Cow::Borrowed(&self.model.unknown_surface),
                PieceKind::Unknown => Cow::Borrowed(piece),
                _ => {
                    let piece = match piece.strip_prefix(SPACE) {
                        Some(rest) if start => rest,
                        _ => piece,
                    };
                    Cow::Owned(piece.replace(SPACE, " "))
                }
            };
            text.push_str(&word);
            if !word.is_empty() {
                start = false;
            }
        }
        if !bytes.is_empty() {
            text.push_str(&String::from_utf8_lossy(&bytes));
        }
        text
    }

    fn find_piece(&self, bytes: &[u8]) -> Option<Id> {
        match std::str::from_utf8(bytes) {
            Ok(_) => self.search.get(bytes).copied(),
            // invalid UTF-8 is looked up with replacement characters, as the C# code turns it into characters
            Err(_) => self.search.get(String::from_utf8_lossy(bytes).as_bytes()).copied(),
        }
    }

    /// The best split: for every end position (in bytes) the best piece that ends there.
    fn viterbi(&self, text: &[u8]) -> Vec<(usize, usize, Id)> {
        let n = text.len();
        let mut best_id = vec![0 as Id; n + 1];
        let mut best_score = vec![0f32; n + 1];
        let mut best_start: Vec<Option<usize>> = vec![None; n + 1];
        let unknown_score = self.min_score - UNKNOWN_PENALTY;
        let mut start = 0;
        while start < n {
            let here = best_score[start];
            let character_length = utf8_length(&text[start..]).min(n - start).max(1);
            let mut single_character = false;
            let mut end = start + 1;
            while end <= n && end - start <= self.max_bytes {
                if end < n && (text[end] & 0xC0) == 0x80 {
                    end += 1;
                    continue;
                }
                if let Some(id) = self.find_piece(&text[start..end]) {
                    let piece = &self.model.pieces[id as usize];
                    if piece.kind != PieceKind::Unused {
                        let length = end - start;
                        let candidate = if piece.kind == PieceKind::UserDefined {
                            (f64::from(length as f32 * self.max_score) - 0.1 + f64::from(here)) as f32
                        } else {
                            piece.score + here
                        };
                        if best_start[end].is_none() || candidate > best_score[end] {
                            best_score[end] = candidate;
                            best_start[end] = Some(start);
                            best_id[end] = id;
                        }
                        if length == character_length {
                            single_character = true;
                        }
                    }
                }
                end += 1;
            }

            if !single_character {
                let end = start + character_length;
                let candidate = unknown_score + here;
                if best_start[end].is_none() || candidate > best_score[end] {
                    best_score[end] = candidate;
                    best_start[end] = Some(start);
                    best_id[end] = self.unk_id;
                }
            }
            start += character_length;
        }

        let mut path = Vec::new();
        let mut end = n;
        while end > 0 {
            // every step above sets the start of its end, so the path is always complete
            let Some(start) = best_start[end] else {
                break;
            };
            path.push((start, end, best_id[end]));
            end = start;
        }
        path.reverse();
        path
    }
}

/// Byte of a `<0xNN>` piece when the model is read: two hexadecimal digits (or `+` and one), as Convert.ToByte in C#.
fn piece_byte(units: &[u16]) -> Option<u8> {
    let text = String::from_utf16(units).ok()?;
    let digits = text.strip_prefix('+').unwrap_or(&text);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(digits, 16).ok()
}

/// Value of a `<0xNN>` byte piece when decoding (spaces around the digits are tolerated as in C#), else nothing.
fn byte_value(text: &str) -> Option<u8> {
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() != 6 || !text.starts_with("<0x") || units[5] != u16::from(b'>') {
        return None;
    }
    // NumberStyles.HexNumber of .NET allows whitespace (tab to CR and space) before and after the digits
    let digits = String::from_utf16(&units[3..5]).ok()?;
    let digits = digits.trim_matches(|c| matches!(c, '\u{9}'..='\u{d}' | ' '));
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(digits, 16).ok()
}

//! The tokenizer of Marian models: the source text is split by the source SentencePiece model, the pieces become ids of
//! the shared vocabulary (unknown ones the unknown id) and the end of sentence is added. Special tokens written in the
//! text stay whole, a language label ">>xxx<<" at the start is one token. The translation is put together by the target
//! SentencePiece model, without the special tokens. Gives the same ids and text as `MarianTokenizer.cs` (and as the
//! MarianTokenizer of Hugging Face transformers without the Moses normalization of punctuation).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::error::Error;
use crate::json::{self, Value};

use super::config::MarianConfig;
use super::model_file::ModelFile;
use super::normalizer::SPACE;
use super::sentencepiece::{SpmModel, SpmTokenizer};
use super::sentences::is_word_character;
use super::Id;

pub struct MarianTokenizer {
    source: SpmTokenizer,
    target: SpmTokenizer,
    vocabulary: HashMap<Arc<str>, Id>,
    /// id → piece (of an id with several pieces the last in the order of the vocabulary)
    pieces: HashMap<Id, Arc<str>>,
    vocab_size: usize,
    /// special tokens (not empty)
    special: Vec<String>,
    special_ids: HashSet<Id>,
    unk_id: Id,
    eos_id: Id,
    target_token: Option<String>,
    label_id: Option<Id>,
}

impl MarianTokenizer {
    /// The tokenizer of an `.iris` file: the blobs `source.spm`, `target.spm`, `vocab.json` and the settings of the model.
    pub fn from_file(file: &ModelFile, config: &MarianConfig) -> Result<Self, Error> {
        let tokenizer = Self::new(
            SpmModel::from_bytes(&file.blob("source.spm")?)?,
            SpmModel::from_bytes(&file.blob("target.spm")?)?,
            read_vocabulary(&file.blob("vocab.json")?)?,
            &config.special_tokens,
            config.unk_id,
            config.eos_id,
            config.target_token.as_deref(),
        )?;
        if tokenizer.vocab_size > config.vocab_size {
            return Err(Error::Format(format!(
                "Marian model: the vocabulary has {} ids, the model {}",
                tokenizer.vocab_size, config.vocab_size
            )));
        }
        Ok(tokenizer)
    }

    /// `vocabulary`: pairs piece → id in the order of `vocab.json` (of a repeated piece the last id counts).
    pub fn new(
        source: SpmModel,
        target: SpmModel,
        vocabulary: Vec<(String, Id)>,
        special_tokens: &HashMap<String, Id>,
        unk_id: Id,
        eos_id: Id,
        target_token: Option<&str>,
    ) -> Result<Self, Error> {
        // the order of a .NET dictionary: a piece stays at its first place, with its last id
        let mut order: Vec<(Arc<str>, Id)> = Vec::with_capacity(vocabulary.len());
        let mut index: HashMap<Arc<str>, usize> = HashMap::with_capacity(vocabulary.len());
        for (piece, id) in vocabulary {
            match index.get(piece.as_str()) {
                Some(&i) => order[i].1 = id,
                None => {
                    let piece: Arc<str> = piece.into();
                    index.insert(piece.clone(), order.len());
                    order.push((piece, id));
                }
            }
        }
        let label_id = match target_token {
            None => None,
            Some(label) => Some(
                special_tokens
                    .get(label)
                    .or_else(|| index.get(label).map(|&i| &order[i].1))
                    .copied()
                    .ok_or_else(|| Error::Format(format!("the target token {label} is not in the vocabulary")))?,
            ),
        };
        let vocab_size = order.iter().map(|&(_, id)| id as usize + 1).max().unwrap_or(0);
        let mut pieces = HashMap::with_capacity(order.len());
        for (piece, id) in &order {
            pieces.insert(*id, piece.clone());
        }
        drop(index);
        let vocabulary = order.into_iter().collect();
        let mut special: Vec<String> = special_tokens.keys().filter(|s| !s.is_empty()).cloned().collect();
        special.sort();
        let mut special_ids: HashSet<Id> = special_tokens.values().copied().collect();
        special_ids.extend([unk_id, eos_id]);
        Ok(Self {
            source: SpmTokenizer::new(source)?,
            target: SpmTokenizer::new(target)?,
            vocabulary,
            pieces,
            vocab_size,
            special,
            special_ids,
            unk_id,
            eos_id,
            target_token: target_token.map(str::to_string),
            label_id,
        })
    }

    /// The label of the target language put before every source text (`None` for a model with one target).
    pub fn target_token(&self) -> Option<&str> {
        self.target_token.as_deref()
    }

    pub fn unk_id(&self) -> Id {
        self.unk_id
    }

    pub fn eos_id(&self) -> Id {
        self.eos_id
    }

    /// The greatest id of the vocabulary + 1.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Ids of a source text, the end of sentence included. A multilingual model gets the label of the target language first,
    /// unless the text starts with a label the model knows (like ">>ces<< text" in Hugging Face). A bare ">>" – a change of
    /// speaker in subtitles – is plain text.
    pub fn encode(&self, text: &str) -> Vec<Id> {
        let mut ids = Vec::new();
        let own_label = self.label_length(text.trim_start()) > 0;
        if let Some(label) = self.label_id {
            if !own_label {
                ids.push(label);
            }
        }
        for (part, special) in self.split(text) {
            if special {
                ids.push(self.id(part));
                continue;
            }
            let mut rest = part;
            // a model with one target follows Hugging Face even for a label it does not know (the unknown id); with a target label
            // only a known one is a label, the rest is text to translate
            if (self.label_id.is_none() || own_label) && rest.starts_with(">>") {
                if let Some(end) = rest.find("<<") {
                    ids.push(self.id(&rest[..end + 2]));
                    rest = &rest[end + 2..];
                }
            }
            ids.extend(self.source.encode(rest).iter().map(|k| self.id(&k.text)));
        }
        ids.push(self.eos_id);
        ids
    }

    /// Ids of a translation (target text): split by the target model, the end of sentence added; special tokens in the text
    /// stay whole.
    pub fn encode_target(&self, text: &str) -> Vec<Id> {
        let mut ids = Vec::new();
        for (part, special) in self.split(text) {
            if special {
                ids.push(self.id(part));
            } else {
                ids.extend(self.target.encode(part).iter().map(|k| self.id(&k.text)));
            }
        }
        ids.push(self.eos_id);
        ids
    }

    /// Text of a translation: special tokens are left out, the pieces are joined by the target model.
    pub fn decode(&self, ids: &[Id]) -> String {
        let pieces: Vec<&str> = ids
            .iter()
            .filter(|id| !self.special_ids.contains(id))
            .map(|&id| self.piece(id))
            .collect();
        self.target
            .decode_pieces(&pieces)
            .replace(SPACE, " ")
            .trim()
            .to_string()
    }

    /// The text a token adds to a translation, a space where a word begins; nothing for a special token.
    pub(crate) fn text_of(&self, id: Id) -> String {
        if self.special_ids.contains(&id) {
            return String::new();
        }
        self.piece(id).replace(SPACE, " ")
    }

    /// Whether a token ends the word before it: it begins with a space or with a character that is in no word.
    pub(crate) fn starts_word(&self, id: Id) -> bool {
        !self.special_ids.contains(&id) && self.piece(id).chars().next().is_some_and(|c| !is_word_character(c))
    }

    /// Length of a label ">>xxx<<" of the vocabulary at the start of the text, 0 when there is none.
    fn label_length(&self, text: &str) -> usize {
        if !text.starts_with(">>") {
            return 0;
        }
        match text.find("<<") {
            Some(end) if end > 2 && self.vocabulary.contains_key(&text[..end + 2]) => end + 2,
            _ => 0,
        }
    }

    fn id(&self, piece: &str) -> Id {
        self.vocabulary.get(piece).copied().unwrap_or(self.unk_id)
    }

    fn piece(&self, id: Id) -> &str {
        self.pieces
            .get(&id)
            .or_else(|| self.pieces.get(&self.unk_id))
            .map_or("<unk>", |piece| &**piece)
    }

    /// The text split at special tokens (leftmost, longest); empty parts are left out.
    fn split<'a>(&'a self, text: &'a str) -> Vec<(&'a str, bool)> {
        let mut parts = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            let found = self
                .special
                .iter()
                .filter(|s| text[i..].starts_with(s.as_str()))
                .max_by_key(|s| s.len());
            match found {
                None => i += text[i..].chars().next().map_or(1, char::len_utf8),
                Some(token) => {
                    if i > start {
                        parts.push((&text[start..i], false));
                    }
                    parts.push((token.as_str(), true));
                    i += token.len();
                    start = i;
                }
            }
        }
        if text.len() > start {
            parts.push((&text[start..], false));
        }
        parts
    }
}

/// Reads the vocabulary (`vocab.json` of a Marian model: piece → id) in the order of the file, repeated pieces included.
pub fn read_vocabulary(json: &[u8]) -> Result<Vec<(String, Id)>, Error> {
    let error = |co: String| Error::Format(format!("vocabulary of the Marian model: {co}"));
    let Value::Object(pairs) = json::parse(json).map_err(&error)? else {
        return Err(error("not an object piece → id".into()));
    };
    pairs
        .into_iter()
        .map(|(piece, id)| {
            // the C# code keeps a negative id in the vocabulary, but the model refuses it; here it is refused at once
            let id = id
                .as_i64()
                .and_then(|id| i32::try_from(id).ok())
                .and_then(|id| Id::try_from(id).ok())
                .ok_or_else(|| error(format!("the id of piece {piece} is not a whole number from 0")))?;
            Ok((piece, id))
        })
        .collect()
}

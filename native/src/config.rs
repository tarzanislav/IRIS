//! Settings of a Marian model (MarianMT of OPUS-MT) and of its search – the "config" of the header of an `.iris` file
//! of kind "marian". Damaged or unsupported settings are refused when the model is read, not in the middle of a
//! translation. The same conditions as `MarianConfig.cs`.

use std::collections::HashMap;

use crate::error::Error;
use crate::json::{Object, Value};

use super::model_file::ModelFile;
use super::Id;

/// Activation function of the feed-forward layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// "swish" or "silu": x · σ(x)
    Swish,
    /// "relu": max(0, x)
    Relu,
}

/// When beam search may stop ("early_stopping" of Hugging Face transformers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyStopping {
    /// false: when no running beam can beat the worst finished one at the current length.
    Heuristic,
    /// true: as soon as there are as many finished hypotheses as beams.
    Always,
    /// "never": only when no beam can get better even at the greatest possible length.
    Never,
}

/// How the translation is searched for: beams, length, bad and forced tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchSettings {
    /// Number of beams; 1 = greedy.
    pub beams: usize,
    /// Longest output, the start token of the decoder included.
    pub max_length: usize,
    /// The score of a finished hypothesis is divided by length^penalty.
    pub length_penalty: f32,
    pub early_stopping: EarlyStopping,
    /// Tokens that are never generated (the padding of Marian).
    pub bad_tokens: Vec<Id>,
    /// Tokens forced at the last possible place (the end of sentence); empty = none.
    pub forced_eos: Vec<Id>,
    /// Normalize the log-probabilities again after tokens were banned or forced.
    pub renormalize: bool,
    pub eos_id: Id,
    pub start_id: Id,
}

/// Shape and special tokens of a Marian model.
#[derive(Debug, Clone, PartialEq)]
pub struct MarianConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_heads: usize,
    pub encoder_ffn: usize,
    pub decoder_ffn: usize,
    pub vocab_size: usize,
    pub max_positions: usize,
    pub activation: Activation,
    /// Embeddings are multiplied by √d_model.
    pub scale_embedding: bool,
    pub norm_epsilon: f32,
    pub pad_id: Id,
    pub eos_id: Id,
    pub unk_id: Id,
    pub decoder_start_id: Id,
    /// Special tokens: kept whole in the source text and left out of the translation.
    pub special_tokens: HashMap<String, Id>,
    /// Label of the target language that a multilingual model needs as the first source token (e.g. ">>ces<<"); `None` for a
    /// model with one target language.
    pub target_token: Option<String>,
    /// Direction of the pack (e.g. "ru-cs") when the converter wrote it.
    pub pair: Option<String>,
    pub search: SearchSettings,
}

impl MarianConfig {
    /// Settings from a model file of kind "marian".
    pub fn from_file(file: &ModelFile) -> Result<Self, Error> {
        if file.kind() != "marian" {
            return Err(Error::Format(format!("not a Marian model (kind '{}')", file.kind())));
        }
        Self::from_json(file.config().unwrap_or(&Object::new()))
    }

    /// Reads the "config" of the header; damaged settings are a format error.
    pub fn from_json(config: &Object) -> Result<Self, Error> {
        let required = |key: &str| match config.get(key) {
            None | Some(Value::Null) => Err(error(&format!("config.{key} is missing"))),
            Some(v) => whole(v, key),
        };
        let mut special = HashMap::new();
        if let Some(Value::Object(tokens)) = config.get("special_tokens") {
            for (text, id) in tokens.iter() {
                special.insert(text.to_string(), whole(id, "special_tokens")?);
            }
        }
        let end = required("eos_id")?;
        let start = required("decoder_start_id")?;
        let empty = Object::new();
        let g = match config.get("generation") {
            Some(Value::Object(g)) => g,
            _ => &empty,
        };
        let search = RawSearch {
            beams: optional(g, "num_beams", whole)?.unwrap_or(4),
            max_length: optional(g, "max_length", whole)?.unwrap_or(512),
            length_penalty: optional(g, "length_penalty", decimal)?.unwrap_or(1.0),
            early_stopping: match g.get("early_stopping") {
                None | Some(Value::Null) => EarlyStopping::Heuristic,
                Some(Value::Bool(true)) => EarlyStopping::Always,
                Some(Value::Bool(false)) => EarlyStopping::Heuristic,
                Some(Value::String(s)) if s == "never" => EarlyStopping::Never,
                Some(other) => return Err(error(&format!("early_stopping {other} is not supported"))),
            },
            bad_tokens: list(g.get("bad_tokens"), "bad_tokens")?,
            forced_eos: list(g.get("forced_eos"), "forced_eos")?,
            renormalize: optional(g, "renormalize", boolean)?.unwrap_or(false),
        };
        let activation = optional(config, "activation", text)?.unwrap_or_else(|| "swish".into());
        let surove = Raw {
            d_model: required("d_model")?,
            encoder_layers: required("encoder_layers")?,
            decoder_layers: required("decoder_layers")?,
            encoder_heads: required("encoder_heads")?,
            decoder_heads: required("decoder_heads")?,
            encoder_ffn: required("encoder_ffn")?,
            decoder_ffn: required("decoder_ffn")?,
            vocab_size: required("vocab_size")?,
            max_positions: required("max_positions")?,
            scale_embedding: optional(config, "scale_embedding", boolean)?.unwrap_or(true),
            norm_epsilon: optional(config, "layer_norm_eps", decimal)?.unwrap_or(1e-5),
            pad_id: required("pad_id")?,
            eos_id: end,
            unk_id: required("unk_id")?,
            decoder_start_id: start,
            target_token: optional(config, "target_token", text)?,
            pair: optional(config, "pair", text)?,
        };
        validate(surove, activation, special, search)
    }
}

/// The values as they are in the JSON (before their ranges are checked).
struct Raw {
    d_model: i32,
    encoder_layers: i32,
    decoder_layers: i32,
    encoder_heads: i32,
    decoder_heads: i32,
    encoder_ffn: i32,
    decoder_ffn: i32,
    vocab_size: i32,
    max_positions: i32,
    scale_embedding: bool,
    norm_epsilon: f32,
    pad_id: i32,
    eos_id: i32,
    unk_id: i32,
    decoder_start_id: i32,
    target_token: Option<String>,
    pair: Option<String>,
}

struct RawSearch {
    beams: i32,
    max_length: i32,
    length_penalty: f32,
    early_stopping: EarlyStopping,
    bad_tokens: Vec<i32>,
    forced_eos: Vec<i32>,
    renormalize: bool,
}

// the same conditions as MarianConfig.Validate in C#
/// Most positions a model may have (Marian models have 512).
pub const MOST_POSITIONS: i32 = 16_384;

fn validate(s: Raw, activation: String, special: HashMap<String, i32>, g: RawSearch) -> Result<MarianConfig, Error> {
    let require = |condition: bool, co: &str| if condition { Ok(()) } else { Err(error(co)) };
    require(
        s.d_model > 0 && s.encoder_layers > 0 && s.decoder_layers > 0 && s.encoder_ffn > 0 && s.decoder_ffn > 0,
        "the sizes must be positive",
    )?;
    require(
        s.encoder_heads > 0
            && s.decoder_heads > 0
            && s.d_model % s.encoder_heads == 0
            && s.d_model % s.decoder_heads == 0,
        "d_model must be divisible by the number of heads",
    )?;
    require(
        s.vocab_size > 0 && s.max_positions > 0,
        "the vocabulary and the positions must not be empty",
    )?;
    // a damaged file must not ask for memory that no computer has (the positions are a table of max_positions × d_model)
    require(
        s.max_positions <= MOST_POSITIONS,
        &format!("max_positions must be at most {MOST_POSITIONS}"),
    )?;
    let activation = match activation.as_str() {
        "swish" | "silu" => Activation::Swish,
        "relu" => Activation::Relu,
        other => {
            return Err(error(&format!(
                "activation {other} is not supported (swish, silu, relu)"
            )))
        }
    };
    let token = |id: i32| u32::try_from(id).ok().filter(|&id| id < s.vocab_size as u32);
    let (Some(pad), Some(end), Some(unknown), Some(start)) = (
        token(s.pad_id),
        token(s.eos_id),
        token(s.unk_id),
        token(s.decoder_start_id),
    ) else {
        return Err(error("the special tokens must lie in the vocabulary"));
    };
    let special = special
        .into_iter()
        .map(|(text, id)| token(id).map(|id| (text, id)))
        .collect::<Option<HashMap<_, _>>>()
        .ok_or_else(|| error("the special tokens must lie in the vocabulary"))?;
    if let Some(label) = &s.target_token {
        require(
            label.starts_with(">>") && label.ends_with("<<") && special.contains_key(label),
            &format!("the target token {label} must look like >>xxx<< and be a special token of the model"),
        )?;
    }
    let token_list = |ids: &[i32]| ids.iter().map(|&id| token(id)).collect::<Option<Vec<_>>>();
    let (Some(bad_tokens), Some(forced_eos)) = (token_list(&g.bad_tokens), token_list(&g.forced_eos)) else {
        return Err(error("the bad and the forced tokens must lie in the vocabulary"));
    };
    let most = crate::search::most_beams(s.vocab_size as usize);
    require(
        g.beams >= 1 && g.beams as usize <= most,
        &format!("num_beams must be 1 to {most}"),
    )?;
    require(
        g.max_length >= 2 && g.max_length - 1 <= s.max_positions,
        &format!("max_length must be 2 to {}", i64::from(s.max_positions) + 1),
    )?;
    require(g.length_penalty.is_finite(), "length_penalty must be a number")?;
    Ok(MarianConfig {
        d_model: s.d_model as usize,
        encoder_layers: s.encoder_layers as usize,
        decoder_layers: s.decoder_layers as usize,
        encoder_heads: s.encoder_heads as usize,
        decoder_heads: s.decoder_heads as usize,
        encoder_ffn: s.encoder_ffn as usize,
        decoder_ffn: s.decoder_ffn as usize,
        vocab_size: s.vocab_size as usize,
        max_positions: s.max_positions as usize,
        activation,
        scale_embedding: s.scale_embedding,
        norm_epsilon: s.norm_epsilon,
        pad_id: pad,
        eos_id: end,
        unk_id: unknown,
        decoder_start_id: start,
        special_tokens: special,
        target_token: s.target_token,
        pair: s.pair,
        search: SearchSettings {
            beams: g.beams as usize,
            max_length: g.max_length as usize,
            length_penalty: g.length_penalty,
            early_stopping: g.early_stopping,
            bad_tokens,
            forced_eos,
            renormalize: g.renormalize,
            eos_id: end,
            start_id: start,
        },
    })
}

fn error(co: &str) -> Error {
    Error::Format(format!("Marian model: {co}"))
}

/// A whole number in the range of int32 (1.0, "9" and 3e9 are not).
fn whole(value: &Value, key: &str) -> Result<i32, Error> {
    value
        .as_i64()
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| error(&format!("config.{key} is not a whole number")))
}

/// A float32 number (finite, as System.Text.Json reads it); text is not a number.
fn decimal(value: &Value, key: &str) -> Result<f32, Error> {
    value
        .as_f32()
        .filter(|v| v.is_finite())
        .ok_or_else(|| error(&format!("config.{key} is not a number")))
}

fn boolean(value: &Value, key: &str) -> Result<bool, Error> {
    value
        .as_bool()
        .ok_or_else(|| error(&format!("config.{key} is neither true nor false")))
}

fn text(value: &Value, key: &str) -> Result<String, Error> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| error(&format!("config.{key} is not text")))
}

/// A value that may be missing (`null` = missing too).
fn optional<T>(object: &Object, key: &str, read_at: fn(&Value, &str) -> Result<T, Error>) -> Result<Option<T>, Error> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => read_at(v, key).map(Some),
    }
}

/// An array of whole numbers; anything but an array = empty (as in C#), `null` in the array is an error.
fn list(value: Option<&Value>, key: &str) -> Result<Vec<i32>, Error> {
    match value {
        Some(Value::Array(array)) => array.iter().map(|v| whole(v, key)).collect(),
        _ => Ok(Vec::new()),
    }
}

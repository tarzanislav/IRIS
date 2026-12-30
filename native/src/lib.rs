//! The translation core of IRIS: Marian models (OPUS-MT, MultiSlav) in `.iris` files, int8 or float32 weights, greedy
//! and beam search – the same translations as the C# core (`src/Iris.Core`), to the bit, in less time and memory.
//! Standard library only: no crates, neither for the build nor for the tests.
//!
//! The first version was the translator of Kometa (<https://github.com/tarzanislav/kometa>, commit 27f2026, the same
//! author), which was itself a rewrite of the C# core of IRIS 0.6.2. IRIS and Kometa share this one from now on.
//!
//! - [`model_file`] – the `.iris` file (header in JSON, tensors f32/i8, blobs), [`matrix`] (int8 with scales),
//! - [`config`] – settings of a Marian model and of its search,
//! - [`sentencepiece`], [`tokenizer`] – text ↔ ids; [`sentences`] – text ↔ sentences,
//! - [`kernels`] – the arithmetic (AVX2 + FMA, NEON, plain Rust), [`marian`] – the model, [`search`] – the search,
//! - [`words`], [`wishes`] – terms with inflected forms, words to avoid and the search for them,
//! - [`memory`] – the memory of corrected sentences and the glossary of names,
//! - [`adapter`] – what IRIS learned from corrections for one model,
//! - [`translator`] – all of it together, and routes through other languages,
//! - [`provenance`] – what a translation was made with,
//! - [`ffi`] – the C interface for other languages (`include/iris_core.h`),
//! - [`team`] – threads that compute one thing together (also for `iris-learn`),
//! - [`json`], [`sha256`], [`error`] – own small tools.

pub mod adapter;
pub mod config;
pub mod error;
pub mod ffi;
pub mod json;
pub mod kernels;
pub mod marian;
pub mod matrix;
pub mod memory;
pub mod model_file;
mod nfc;
mod nfc_data;
mod normalizer;
pub mod provenance;
pub mod search;
pub mod sentencepiece;
pub mod sentences;
pub mod sha256;
pub mod team;
pub mod tokenizer;
pub mod translator;
pub mod wishes;
pub mod words;

mod characters;

#[cfg(test)]
mod tests_model;
#[cfg(test)]
mod tests_text;
#[cfg(test)]
mod tests_wishes;

/// Raised only when the same models and settings can give another text than before – never for speed or memory. The same
/// number as `Provenance.Behaviour` of the C# core: programs that keep translations learn from it which ones are outdated.
pub const BEHAVIOUR: u32 = 1;

/// Id of a token (a piece of the vocabulary).
pub type Id = u32;

pub use adapter::Adapter;
pub use config::MarianConfig;
pub use error::Error;
pub use marian::Marian;
pub use memory::{Glossary, TranslationMemory};
pub use model_file::ModelFile;
pub use tokenizer::MarianTokenizer;
pub use translator::{Origin, Packs, Pair, RouteTranslator, TranslatedSentence, TranslatedText, Translator, Wishes};
pub use words::{AvoidedWords, Terms};

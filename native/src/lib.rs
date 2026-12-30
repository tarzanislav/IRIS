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
//! - [`translator`] – all of it together, and routes through other languages,
//! - [`json`], [`sha256`], [`error`] – own small tools.

pub mod config;
pub mod error;
pub mod json;
pub mod kernels;
pub mod marian;
pub mod matrix;
pub mod model_file;
mod normalizer;
pub mod search;
pub mod sentencepiece;
pub mod sentences;
pub mod sha256;
pub mod tokenizer;
pub mod translator;

mod characters;

#[cfg(test)]
mod tests_model;
#[cfg(test)]
mod tests_text;

/// Id of a token (a piece of the vocabulary).
pub type Id = u32;

pub use config::MarianConfig;
pub use error::Error;
pub use marian::Marian;
pub use model_file::ModelFile;
pub use tokenizer::MarianTokenizer;
pub use translator::{Packs, Pair, RouteTranslator, Translator};

//! Learning of IRIS on ordinary processors, forwards and backwards by own code: now the line reader (OCR), later the
//! translation models. Standard library only, next to the core of translation (`iris-core`), whose threads
//! ([`iris_core::team`]), kernels and files it uses.
//!
//! - [`gemm`] – the product of matrices, in which nearly all the time of learning is spent,
//! - [`lstm`] – the bidirectional LSTM layer, [`ctc`] – the loss of a line and its gradient,
//! - `lanes` – registers of floats and e^x, σ, tanh on them, one source for every processor.
//!
//! Every result is the same to the bit for any number of threads: work is cut into pieces by its size, never by the
//! number of threads, and parts are summed in their order.

pub mod ctc;
pub mod gemm;
mod lanes;
pub mod lstm;

#[cfg(test)]
mod tests;

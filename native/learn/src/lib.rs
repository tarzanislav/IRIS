//! Learning of IRIS on ordinary processors, forwards and backwards by own code: now the line reader (OCR), later the
//! translation models. Standard library only, next to the core of translation (`iris-core`), whose threads
//! ([`iris_core::team`]), kernels and files it uses.
//!
//! - [`gemm`] – the product of matrices, in which nearly all the time of learning is spent,
//! - [`conv`] – the convolution blocks of the line reader, there and back,
//! - [`lstm`] – the bidirectional LSTM layer, [`ctc`] – the loss of a line and its gradient,
//! - [`shape`], [`weights`] – what the line reader looks like and its parameters (or their gradients),
//! - [`adamw`] – the optimizer, [`files`] – the files of the learning and of the finished reader,
//! - `lanes` – registers of floats and e^x, σ, tanh on them, one source for every processor.
//!
//! Every result is the same to the bit for any number of threads: work is cut into pieces by its size, never by the
//! number of threads, and parts are summed in their order.

pub mod adamw;
pub mod conv;
pub mod ctc;
pub mod files;
pub mod gemm;
mod lanes;
pub mod lstm;
pub mod shape;
pub mod weights;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_golden;

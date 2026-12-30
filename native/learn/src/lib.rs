//! Learning of IRIS on ordinary processors, forwards and backwards by own code: now the line reader (OCR), later the
//! translation models. Standard library only, next to the core of translation (`iris-core`), whose threads
//! ([`iris_core::team`]), kernels and files it uses.
//!
//! - [`gemm`] – the product of matrices, in which nearly all the time of learning is spent.
//!
//! Every result is the same to the bit for any number of threads: work is cut into pieces by its size, never by the
//! number of threads, and parts are summed in their order.

pub mod draw;
pub mod gemm;

//! A weight matrix `[rows, columns]` – float32, or int8 with one scale per row (symmetric, per output). Rows are the
//! outputs of a dense layer or the tokens of the vocabulary; [`kernels`] multiply it.

use crate::error::Error;

use super::kernels::{self, KernelPath};

/// Values of the matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum Weights {
    F32(Vec<f32>),
    /// value = int8 × scale of the row
    I8 {
        values: Vec<i8>,
        scales: Vec<f32>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    weights: Weights,
}

impl Matrix {
    pub fn from_f32(values: Vec<f32>, rows: usize, columns: usize) -> Result<Self, Error> {
        check_size(values.len(), rows, columns)?;
        Ok(Self {
            rows,
            columns,
            weights: Weights::F32(values),
        })
    }

    pub fn from_i8(values: Vec<i8>, scales: Vec<f32>, rows: usize, columns: usize) -> Result<Self, Error> {
        check_size(values.len(), rows, columns)?;
        if scales.len() != rows {
            return Err(Error::Format(format!(
                "int8 matrix: {} scales for {rows} rows",
                scales.len()
            )));
        }
        Ok(Self {
            rows,
            columns,
            weights: Weights::I8 { values, scales },
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    pub fn is_int8(&self) -> bool {
        matches!(self.weights, Weights::I8 { .. })
    }

    /// y[t] = x[t] · Mᵀ + bias for each of the `n` rows of x (columns values per row of x, rows values per row of y) – with
    /// the kernels of `path`.
    pub fn linear(&self, path: KernelPath, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32]) {
        kernels::linear(path, x, n, self, bias, y);
    }

    /// One row as float32 (the vector of a token); `output` is as long as the number of columns.
    pub fn row(&self, row: usize, output: &mut [f32]) {
        let range = row * self.columns..(row + 1) * self.columns;
        match &self.weights {
            Weights::F32(values) => output.copy_from_slice(&values[range]),
            Weights::I8 { values, scales } => {
                let scale = scales[row];
                for (v, &h) in output.iter_mut().zip(&values[range]) {
                    *v = f32::from(h) * scale;
                }
            }
        }
    }
}

fn check_size(length: usize, rows: usize, columns: usize) -> Result<(), Error> {
    if rows.checked_mul(columns) != Some(length) {
        return Err(Error::Format(format!(
            "matrix: {length} values are not {rows} × {columns}"
        )));
    }
    Ok(())
}

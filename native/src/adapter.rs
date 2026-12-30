//! What IRIS learned for one model: a low-rank part for some of its dense layers, W' = W + scale · B·A (`Adapter.cs`). The
//! model is never changed; an adapter is a small file of its own (kind "iris-adapter") that records which model it belongs
//! to. The core only uses adapters, they are learned by the C# part of IRIS.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::Error;
use crate::json::Value;

use super::matrix::Matrix;
use super::model_file::ModelFile;

/// Kind of an adapter file.
pub const KIND: &str = "iris-adapter";

/// The learned part of one dense layer.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRank {
    /// [rank, inputs]: what the layer looks at
    pub(crate) a: Matrix,
    /// [outputs, rank]: how it changes the output
    pub(crate) b: Matrix,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Adapter {
    pub(crate) scale: f32,
    base_sha256: String,
    /// dense layer (e.g. "dec.0.self.q") → its learned part
    pub(crate) layers: BTreeMap<String, LowRank>,
}

impl Adapter {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut start = [0u8; 8];
        let sealed = std::fs::File::open(path).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut start));
        if sealed.is_ok() && &start == b"IRISVLT1" {
            return Err(Error::Unsupported(
                "the adapter is sealed in a vault (learned from private data) – it opens only with the vault's password".into(),
            ));
        }
        Self::from_file(&ModelFile::open(path)?)
    }

    pub fn from_file(file: &ModelFile) -> Result<Self, Error> {
        let error = |what: &str| Error::Format(format!("adapter: {what}"));
        if file.kind() != KIND {
            return Err(Error::Format(format!("not an IRIS adapter (kind '{}')", file.kind())));
        }
        let config = file.config().ok_or_else(|| error("config is missing"))?;
        let rank = config
            .get("rank")
            .and_then(Value::as_i64)
            .ok_or_else(|| error("rank is missing"))?;
        let alpha = config
            .get("alpha")
            .and_then(Value::as_f32)
            .ok_or_else(|| error("alpha is missing"))?;
        let base = config
            .get("base_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| error("base_sha256 is missing"))?;
        let rank = i32::try_from(rank)
            .ok()
            .filter(|&r| r >= 1)
            .ok_or_else(|| error("rank is wrong"))?;
        if !alpha.is_finite() {
            return Err(error("alpha is wrong"));
        }
        let names = config
            .get("layers")
            .and_then(Value::as_array)
            .ok_or_else(|| error("layers are missing"))?;
        let mut layers = BTreeMap::new();
        for name in names {
            let name = name.as_str().ok_or_else(|| error("a layer has no name"))?;
            let shape = |part: &str| {
                let tensor = file.tensor(&format!("{name}.{part}")).map(|t| t.shape.clone());
                tensor.ok_or_else(|| error(&format!("{name}.{part} is missing")))
            };
            let (rank, a, b) = (rank as usize, shape("lora_a")?, shape("lora_b")?);
            let (&[a_rank, inputs], &[outputs, b_rank]) = (&a[..], &b[..]) else {
                return Err(error(&format!("{name} has a wrong shape")));
            };
            if a_rank != rank || b_rank != rank {
                return Err(error(&format!("{name} has a wrong shape")));
            }
            let layer = LowRank {
                a: Matrix::from_f32(file.f32(&format!("{name}.lora_a"), &a)?, rank, inputs)?,
                b: Matrix::from_f32(file.f32(&format!("{name}.lora_b"), &b)?, outputs, rank)?,
            };
            layers.insert(name.to_string(), layer);
        }
        Ok(Self {
            scale: alpha / rank as f32,
            base_sha256: base.to_string(),
            layers,
        })
    }

    /// SHA-256 of the model file the adapter was learned on.
    pub fn base_sha256(&self) -> &str {
        &self.base_sha256
    }
}

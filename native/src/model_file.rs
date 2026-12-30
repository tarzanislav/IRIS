//! The IRIS model file (`.iris`) – one file carries all a model needs: settings, tensors (weights), blobs (the
//! SentencePiece models, the vocabulary) and provenance (source, licence). Layout: "IRISMDL1", the length of the header
//! (8 bytes, little endian), the header in JSON (format 1), then the data – every item at a 64-byte boundary from the
//! start of the data. The file is not read whole: the header when it is opened, each tensor on demand straight into its
//! own `Vec`, so loading takes about as much memory as the model itself. The core only reads model files; they are
//! written by the C# part of IRIS (`Iris.Core/Model/ModelFile.cs`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use crate::error::Error;
use crate::json::{self, Object, Value};

use super::matrix::Matrix;

/// The version of the format this core reads.
pub const FORMAT: i64 = 1;
const MAGIC: &[u8; 8] = b"IRISMDL1";
const ALIGNMENT: u64 = 64;

/// Type of the elements of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementType {
    F32,
    I8,
    U8,
}

impl ElementType {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "f32" => Some(Self::F32),
            "i8" => Some(Self::I8),
            "u8" => Some(Self::U8),
            _ => None,
        }
    }

    /// The name in the header ("f32", "i8", "u8").
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I8 => "i8",
            Self::U8 => "u8",
        }
    }

    pub fn size(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// Where a tensor or a blob lies in the data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub kind: ElementType,
    pub shape: Vec<usize>,
    /// Offset from the start of the data (bytes).
    pub offset: u64,
    /// Length in bytes.
    pub length: u64,
}

impl TensorInfo {
    /// Number of elements (the product of the shape).
    pub fn count(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

enum Source {
    File(Mutex<File>),
    Memory(Vec<u8>),
}

/// An open IRIS model file.
pub struct ModelFile {
    header: Object,
    source: Source,
    data_start: u64,
    tensors: Entries,
    blobs: Entries,
}

/// Tensors or blobs in the order of the header (a repeated name: the last one, in the place of the first).
#[derive(Default)]
struct Entries {
    list: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl Entries {
    fn add(&mut self, info: TensorInfo) {
        match self.index.get(&info.name) {
            Some(&i) => self.list[i] = info,
            None => {
                self.index.insert(info.name.clone(), self.list.len());
                self.list.push(info);
            }
        }
    }

    fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.list[i])
    }
}

impl ModelFile {
    /// Opens a model file and reads its header (tensors are read on demand).
    pub fn open(path: &Path) -> Result<Self, Error> {
        let mut file = File::open(path)?;
        let length = file.metadata()?.len();
        let mut start = [0u8; 16];
        if length < 16 {
            return Err(not_a_model());
        }
        read_exactly(&mut file, &mut start)?;
        let header_length = header_length(&start, length)?;
        let mut header = vec![0u8; header_length];
        read_exactly(&mut file, &mut header)?;
        let data_start = align(16 + header_length as u64);
        Self::assemble(
            &header,
            Source::File(Mutex::new(file)),
            data_start,
            length.saturating_sub(data_start),
        )
    }

    /// A model file that is already in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        let Some(start) = bytes.first_chunk::<16>() else {
            return Err(not_a_model());
        };
        let length = bytes.len() as u64;
        let header_length = header_length(start, length)?;
        let data_start = align(16 + header_length as u64);
        let header = bytes[16..16 + header_length].to_vec();
        Self::assemble(
            &header,
            Source::Memory(bytes),
            data_start,
            length.saturating_sub(data_start),
        )
    }

    fn assemble(json: &[u8], source: Source, data_start: u64, data_length: u64) -> Result<Self, Error> {
        let header = read_header(json)?;
        let tensors = entries(&header, "tensors", data_length)?;
        let blobs = entries(&header, "blobs", data_length)?;
        Ok(Self {
            header,
            source,
            data_start,
            tensors,
            blobs,
        })
    }

    /// The whole header (kind, settings, provenance …).
    pub fn header(&self) -> &Object {
        &self.header
    }

    /// Kind of the model ("marian"); empty when the header does not say.
    pub fn kind(&self) -> &str {
        self.header.get("kind").and_then(Value::as_str).unwrap_or("")
    }

    /// Settings of the model ("config") when they are an object.
    pub fn config(&self) -> Option<&Object> {
        self.header.get("config").and_then(Value::as_object)
    }

    /// Provenance of the model (source, revision, licence, checksums) when it is an object.
    pub fn provenance(&self) -> Option<&Object> {
        self.header.get("provenance").and_then(Value::as_object)
    }

    /// Tensors in the order of the header.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors.list
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Blobs in the order of the header.
    pub fn blobs(&self) -> &[TensorInfo] {
        &self.blobs.list
    }

    /// A float32 tensor; a non-empty `shape` is checked too.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let info = self.info(name, ElementType::F32, shape)?;
        let mut values = Vec::with_capacity(info.count() as usize);
        // in chunks, so that a big tensor is not in memory twice (bytes and numbers)
        let mut offset = info.offset;
        let mut left = info.length;
        let mut chunk = vec![0u8; 1 << 16];
        while left > 0 {
            let n = left.min(chunk.len() as u64) as usize;
            self.read_at(offset, &mut chunk[..n])?;
            values.extend(chunk[..n].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)));
            offset += n as u64;
            left -= n as u64;
        }
        Ok(values)
    }

    /// An int8 tensor; a non-empty `shape` is checked too.
    pub fn i8(&self, name: &str, shape: &[usize]) -> Result<Vec<i8>, Error> {
        let info = self.info(name, ElementType::I8, shape)?;
        let mut bytes = vec![0u8; info.length as usize];
        self.read_at(info.offset, &mut bytes)?;
        Ok(bytes.into_iter().map(|b| b as i8).collect())
    }

    /// A tensor as it is stored (bytes, little endian).
    pub fn raw(&self, name: &str) -> Result<Vec<u8>, Error> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("the model has no tensor {name}")))?;
        let mut bytes = vec![0u8; info.length as usize];
        self.read_at(info.offset, &mut bytes)?;
        Ok(bytes)
    }

    pub fn blob(&self, name: &str) -> Result<Vec<u8>, Error> {
        let info = self
            .blobs
            .get(name)
            .ok_or_else(|| Error::Format(format!("the model has no blob {name}")))?;
        let mut bytes = vec![0u8; info.length as usize];
        self.read_at(info.offset, &mut bytes)?;
        Ok(bytes)
    }

    /// A weight matrix: float32, or int8 with the scales of its rows in "name.scale".
    pub fn matrix(&self, name: &str, rows: usize, columns: usize) -> Result<Matrix, Error> {
        if self.tensors.get(name).map(|t| t.kind) == Some(ElementType::I8) {
            let values = self.i8(name, &[rows, columns])?;
            let scales = self.f32(&format!("{name}.scale"), &[rows])?;
            return Matrix::from_i8(values, scales, rows, columns);
        }
        Matrix::from_f32(self.f32(name, &[rows, columns])?, rows, columns)
    }

    fn info(&self, name: &str, kind: ElementType, shape: &[usize]) -> Result<&TensorInfo, Error> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("the model has no tensor {name}")))?;
        if info.kind != kind {
            return Err(Error::Format(format!(
                "tensor {name} is {}, expected {}",
                info.kind.name(),
                kind.name()
            )));
        }
        if !shape.is_empty() && shape != info.shape.as_slice() {
            return Err(Error::Format(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        Ok(info)
    }

    fn read_at(&self, offset: u64, target: &mut [u8]) -> Result<(), Error> {
        if target.is_empty() {
            return Ok(());
        }
        let from = self.data_start + offset;
        match &self.source {
            Source::Memory(bytes) => {
                // the header check has made sure that everything lies in the data
                let from = from as usize;
                target.copy_from_slice(&bytes[from..from + target.len()]);
                Ok(())
            }
            Source::File(file) => {
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                file.seek(SeekFrom::Start(from))?;
                read_exactly(&mut file, target)
            }
        }
    }
}

fn not_a_model() -> Error {
    Error::Format("not an IRIS model file".into())
}

fn read_exactly(file: &mut File, target: &mut [u8]) -> Result<(), Error> {
    file.read_exact(target).map_err(|e| match e.kind() {
        ErrorKind::UnexpectedEof => Error::Format("the model file ends too early".into()),
        _ => Error::Io(e),
    })
}

fn header_length(start: &[u8; 16], file_length: u64) -> Result<usize, Error> {
    if &start[..8] != MAGIC {
        return Err(not_a_model());
    }
    let length = i64::from_le_bytes(start[8..].try_into().expect("8 bytes"));
    if length <= 0 || length > i64::from(i32::MAX) || length as u64 > file_length - 16 {
        return Err(Error::Format("damaged header of the model".into()));
    }
    Ok(length as usize)
}

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn read_header(json: &[u8]) -> Result<Object, Error> {
    let header: Value = json::parse(json).map_err(|e| Error::Format(format!("damaged header of the model ({e})")))?;
    let Value::Object(header) = header else {
        return Err(Error::Format("the header of the model is not an object".into()));
    };
    let format = header.get("format");
    // whole numbers only (1.0 is not format 1, as in the C# code)
    if format.and_then(Value::as_i64) != Some(FORMAT) {
        return Err(Error::Unsupported(format!(
            "model format {} is not supported (this core reads format {FORMAT})",
            format.map_or("?".into(), Value::to_string)
        )));
    }
    Ok(header)
}

/// Tensors or blobs of the header, each checked to lie in the data.
fn entries(header: &Object, key: &str, data_length: u64) -> Result<Entries, Error> {
    let mut entries = Entries::default();
    let Some(Value::Array(list)) = header.get(key) else {
        return Ok(entries);
    };
    for value in list {
        let info =
            info_from_json(value).ok_or_else(|| Error::Format(format!("damaged {key} in the header of the model")))?;
        if info.length > data_length || info.offset > data_length - info.length {
            return Err(Error::Format(format!(
                "{} lies outside the data of the model",
                info.name
            )));
        }
        entries.add(info);
    }
    Ok(entries)
}

/// A tensor or blob of the header, or nothing when it is not complete and consistent.
fn info_from_json(value: &Value) -> Option<TensorInfo> {
    let o = value.as_object()?;
    let name = o.get("name")?.as_str().filter(|n| !n.is_empty())?;
    let kind = ElementType::parse(o.get("dtype")?.as_str()?)?;
    let shape = o
        .get("shape")?
        .as_array()?
        .iter()
        .map(|d| {
            d.as_i64()
                .filter(|&d| (0..=i64::from(i32::MAX)).contains(&d))
                .map(|d| d as usize)
        })
        .collect::<Option<Vec<_>>>()?;
    let offset = u64::try_from(o.get("offset")?.as_i64()?).ok()?;
    let length = u64::try_from(o.get("length")?.as_i64()?).ok()?;
    let count = shape.iter().try_fold(1i64, |a, &d| a.checked_mul(d as i64))?;
    if count.checked_mul(kind.size() as i64)? != length as i64 {
        return None;
    }
    Some(TensorInfo {
        name: name.to_string(),
        kind,
        shape,
        offset,
        length,
    })
}

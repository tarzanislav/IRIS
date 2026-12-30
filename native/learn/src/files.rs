//! The files of the learning of the line reader, as `OcrFiles.cs`: "iris-ocr-train" has everything to go on learning (the
//! weights with the normalization not folded in, its running statistics, the moments of the optimizer and the state of the
//! run; tensors named and shaped as in PyTorch, so tools/ocr reads and writes them too), "iris-ocr" is the reader IRIS
//! uses. The core only reads `.iris` files, so their writer is here.

use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use iris_core::json::{Object, Value};
use iris_core::model_file::FORMAT;
use iris_core::{Error, ModelFile};

use crate::adamw::AdamW;
use crate::conv::EPSILON;
use crate::network::Line;
use crate::shape::OcrShape;
use crate::weights::OcrWeights;

pub const TRAINING_KIND: &str = "iris-ocr-train";
pub const READER_KIND: &str = "iris-ocr";
/// Pictures of lines with their texts, to learn from or to test on.
pub const LINES_KIND: &str = "iris-ocr-lines";

/// Where a learning run stands: steps, minutes and the plan of the rate (its cosine spans the plan, in minutes).
#[derive(Debug, Clone, PartialEq)]
pub struct OcrLearningState {
    pub step: u64,
    pub minutes: f64,
    pub plan_start: f64,
    pub plan_end: f64,
    pub plan_rate: f64,
}

impl Default for OcrLearningState {
    fn default() -> Self {
        Self {
            step: 0,
            minutes: 0.0,
            plan_start: 0.0,
            plan_end: 0.0,
            plan_rate: 1e-3,
        }
    }
}

impl OcrLearningState {
    /// The rate at a moment of the plan: it warms up over the first 500 steps of a run, then the cosine leads from the rate
    /// of the plan down to 2 % of it (the schedule of tools/ocr/train.py).
    pub fn rate(&self, minutes: f64, steps_of_this_run: u64) -> f64 {
        let span = (self.plan_end - self.plan_start).max(1e-9);
        let phase = ((minutes - self.plan_start) / span).clamp(0.0, 1.0);
        let warm = ((steps_of_this_run + 1) as f64 / 500.0).min(1.0);
        self.plan_rate * warm * (0.02 + 0.98 * 0.5 * (1.0 + (PI * phase).cos()))
    }
}

/// Everything a learning file carries.
#[derive(Debug, Clone, PartialEq)]
pub struct Training {
    pub weights: OcrWeights,
    pub adam: AdamW,
    pub state: OcrLearningState,
}

/// Writes everything to go on learning.
pub fn save_training(
    path: &Path,
    w: &OcrWeights,
    adam: &AdamW,
    state: &OcrLearningState,
    provenance: &Object,
) -> Result<(), Error> {
    let mut plan = Object::new();
    plan.push("start", decimal(state.plan_start));
    plan.push("end", decimal(state.plan_end));
    plan.push("rate", decimal(state.plan_rate));
    let mut about = Object::new();
    about.push("step", state.step);
    about.push("minutes", decimal(state.minutes));
    about.push("plan", Value::Object(plan));
    about.push("adam_steps", adam.steps);
    let mut config = w.shape.to_json();
    config.push("state", Value::Object(about));

    let mut tensors = Vec::new();
    for ((tensor, values), moments) in w.learnable().into_iter().zip(w.values()).zip(&adam.moments) {
        for (prefix, values) in [("", values), ("adam.m.", &moments.mean), ("adam.v.", &moments.square)] {
            let name = format!("{prefix}{}", tensor.name);
            tensors.push((name, tensor.shape.clone(), tensor.order.to_file(values)));
        }
    }
    for (name, values) in w.statistics() {
        tensors.push((name, vec![values.len()], values.to_vec()));
    }
    write(path, TRAINING_KIND, config, provenance, &tensors)
}

/// Reads a learning file; moments it does not have start as zeros.
pub fn load_training(path: &Path) -> Result<Training, Error> {
    let file = ModelFile::open(path)?;
    if file.kind() != TRAINING_KIND {
        return Err(Error::Format(format!(
            "not a learning file of the line reader (kind \"{}\")",
            file.kind()
        )));
    }
    let config = file
        .config()
        .ok_or_else(|| Error::Format("the learning file has no config".into()))?;
    let mut w = OcrWeights::new(&crate::shape::OcrShape::from_json(config)?);
    let mut adam = AdamW::new(&w);
    let tensors = w.learnable();
    for ((tensor, values), moments) in tensors.iter().zip(w.values_mut()).zip(&mut adam.moments) {
        let read = |name: &str| Ok::<_, Error>(tensor.order.from_file(file.f32(name, &tensor.shape)?));
        values.copy_from_slice(&read(&tensor.name)?);
        let name = format!("adam.m.{}", tensor.name);
        if file.tensor(&name).is_some() {
            moments.mean = read(&name)?;
            moments.square = read(&format!("adam.v.{}", tensor.name))?;
        }
    }
    for (name, values) in w.statistics_mut() {
        values.copy_from_slice(&file.f32(&name, &[values.len()])?);
    }

    let none = Object::new();
    let part = |of: &Object, name: &str| of.get(name).and_then(Value::as_object).cloned();
    let about = part(config, "state").unwrap_or(none.clone());
    let plan = part(&about, "plan").unwrap_or(none);
    let whole = |name: &str| about.get(name).and_then(Value::as_u64).unwrap_or(0);
    let usual = OcrLearningState::default();
    let state = OcrLearningState {
        step: whole("step"),
        minutes: number(about.get("minutes")).unwrap_or(usual.minutes),
        plan_start: number(plan.get("start")).unwrap_or(usual.plan_start),
        plan_end: number(plan.get("end")).unwrap_or(usual.plan_end),
        plan_rate: number(plan.get("rate")).unwrap_or(usual.plan_rate),
    };
    adam.steps = whole("adam_steps");
    Ok(Training {
        weights: w,
        adam,
        state,
    })
}

/// Writes the reader IRIS uses (as tools/ocr/model.py): every convolution with its normalization folded in (w · γ/σ and
/// β − μ · γ/σ by the running statistics), the two biases of the LSTM summed.
pub fn save_reader(path: &Path, w: &OcrWeights, provenance: &Object) -> Result<(), Error> {
    let mut tensors = Vec::new();
    let learnable = w.learnable();
    for (i, c) in w.convs.iter().enumerate() {
        let scale = |o: usize| c.gamma[o] / (c.variance[o] + EPSILON).sqrt();
        let tensor = &learnable[3 * i];
        let mut weight = tensor.order.to_file(&c.weight);
        for (o, row) in weight.chunks_exact_mut(c.features()).enumerate() {
            row.iter_mut().for_each(|v| *v *= scale(o));
        }
        let bias: Vec<f32> = (0..c.outputs).map(|o| c.beta[o] - c.mean[o] * scale(o)).collect();
        tensors.push((tensor.name.clone(), tensor.shape.clone(), weight));
        tensors.push((format!("conv.{i}.b"), vec![c.outputs], bias));
    }
    for (layer, directions) in w.lstm.iter().enumerate() {
        for (p, direction) in directions.iter().zip(["fw", "bw"]) {
            let gates = 4 * p.hidden;
            let name = |part| format!("lstm.{layer}.{direction}.{part}");
            let bias = p.input_bias.iter().zip(&p.hidden_bias).map(|(a, b)| a + b).collect();
            tensors.push((name("ih"), vec![gates, p.inputs], p.input_weight.clone()));
            tensors.push((name("hh"), vec![gates, p.hidden], p.hidden_weight.clone()));
            tensors.push((name("b"), vec![gates], bias));
        }
    }
    let classes = w.out_bias.len();
    tensors.push(("out.w".into(), vec![classes, 2 * w.shape.hidden], w.out_weight.clone()));
    tensors.push(("out.b".into(), vec![classes], w.out_bias.clone()));
    write(path, READER_KIND, w.shape.to_json(), provenance, &tensors)
}

/// Writes lines of one height: the texts and widths in the config, the ink of all of them one after another in the tensor
/// "ink".
pub fn save_lines(path: &Path, height: usize, lines: &[Line], provenance: &Object) -> Result<(), Error> {
    if let Some(line) = lines.iter().find(|l| l.ink.len() != height * l.width) {
        return Err(Error::Invalid(format!("a line is not {height} × {}", line.width)));
    }
    let mut config = Object::new();
    config.push("height", height);
    config.push("widths", Value::Array(lines.iter().map(|l| l.width.into()).collect()));
    config.push(
        "texts",
        Value::Array(lines.iter().map(|l| l.text.as_str().into()).collect()),
    );
    let ink: Vec<f32> = lines.iter().flat_map(|l| l.ink.iter().copied()).collect();
    write(
        path,
        LINES_KIND,
        config,
        provenance,
        &[("ink".into(), vec![ink.len()], ink)],
    )
}

/// Reads lines for a reader of this shape: they have its height, and their texts become its classes.
pub fn load_lines(path: &Path, shape: &OcrShape) -> Result<Vec<Line>, Error> {
    let file = ModelFile::open(path)?;
    let damaged = |what: &str| Error::Format(format!("the file of lines: {what} is missing or damaged"));
    if file.kind() != LINES_KIND {
        return Err(Error::Format(format!("not a file of lines (kind \"{}\")", file.kind())));
    }
    let config = file.config().ok_or_else(|| damaged("config"))?;
    let height = config.get("height").and_then(Value::as_u64);
    if height != Some(shape.height as u64) {
        return Err(Error::Format(format!("the lines are not {} high", shape.height)));
    }
    let list = |name: &str| config.get(name).and_then(Value::as_array).ok_or_else(|| damaged(name));
    let (widths, texts) = (list("widths")?, list("texts")?);
    if widths.len() != texts.len() {
        return Err(damaged("texts"));
    }
    let mut ink = file.f32("ink", &[]).map_err(|_| damaged("ink"))?.into_iter();
    let mut lines = Vec::with_capacity(widths.len());
    for (width, text) in widths.iter().zip(texts) {
        let width = width.as_u64().ok_or_else(|| damaged("widths"))? as usize;
        let text = text.as_str().ok_or_else(|| damaged("texts"))?;
        let pixels: Vec<f32> = ink.by_ref().take(shape.height * width).collect();
        if pixels.len() != shape.height * width {
            return Err(damaged("ink"));
        }
        let line = Line::new(shape, pixels, width, text)
            .ok_or_else(|| Error::Format(format!("the reader does not know a character of \"{text}\"")))?;
        lines.push(line);
    }
    if ink.next().is_some() {
        return Err(damaged("ink"));
    }
    Ok(lines)
}

/// A float64 as JSON has it: the shortest text that reads back as the same number.
fn decimal(value: f64) -> Value {
    Value::Decimal(value.to_string())
}

fn number(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::Integer(n) => Some(*n as f64),
        Value::Decimal(text) => text.parse().ok(),
        _ => None,
    }
}

/// Name, shape and values.
type Stored = (String, Vec<usize>, Vec<f32>);

/// Tensors lie at whole multiples of this from the start of the data.
const ALIGNMENT: u64 = 64;

/// Writes a model file of float tensors beside the path and then puts it in its place, so nobody ever reads half of it.
fn write(path: &Path, kind: &str, config: Object, provenance: &Object, tensors: &[Stored]) -> Result<(), Error> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::Invalid("the path has no file name".into()))?;
    let name = format!(".{}.{}.tmp", name.to_string_lossy(), std::process::id());
    let temporary = path.with_file_name(name);
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let written = write_plainly(&temporary, kind, config, provenance, tensors);
    let done = written.and_then(|()| fs::rename(&temporary, path));
    if done.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    Ok(done?)
}

fn write_plainly(path: &Path, kind: &str, config: Object, provenance: &Object, tensors: &[Stored]) -> io::Result<()> {
    let mut end = 0u64;
    let mut place = |(name, shape, values): &Stored| {
        let offset = end.next_multiple_of(ALIGNMENT);
        let length = size_of_val(values.as_slice()) as u64;
        end = offset + length;
        let mut item = Object::new();
        item.push("name", name.as_str());
        item.push("dtype", "f32");
        item.push("shape", Value::Array(shape.iter().map(|&n| n.into()).collect()));
        item.push("offset", offset);
        item.push("length", length);
        Value::Object(item)
    };
    let mut header = Object::new();
    header.push("format", FORMAT);
    header.push("kind", kind);
    header.push("config", Value::Object(config));
    header.push("provenance", Value::Object(provenance.clone()));
    header.push("tensors", Value::Array(tensors.iter().map(&mut place).collect()));
    header.push("blobs", Value::Array(Vec::new()));
    let header = Value::Object(header).to_string();

    let mut file = BufWriter::with_capacity(1 << 18, File::create(path)?);
    file.write_all(b"IRISMDL1")?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    let mut position = 16 + header.len() as u64;
    for (_, _, values) in tensors {
        // the start of the data is a multiple too, so the padding can be counted from the start of the file
        let gap = position.next_multiple_of(ALIGNMENT) - position;
        file.write_all(&[0; ALIGNMENT as usize][..gap as usize])?;
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
        position += gap + size_of_val(values.as_slice()) as u64;
    }
    file.into_inner().map_err(io::IntoInnerError::into_error)?.sync_all()
}

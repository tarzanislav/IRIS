//! What a translation was made with, for programs that keep translations and want to know which of them a newer IRIS could
//! make better (`Provenance.cs`): the models, the behaviour of the core and every file and setting that can change the
//! text, the arithmetic too: a processor without AVX2 rounds otherwise, which may – rarely – change a word. Files of the
//! user appear only as SHA-256 – no paths, no names, no content.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::config::MarianConfig;
use crate::error::Error;
use crate::json::{Object, Value};
use crate::kernels::{Arithmetic, KernelPath};
use crate::model_file::ModelFile;
use crate::sha256::Sha256;
use crate::translator::Pair;
use crate::BEHAVIOUR;

/// The files of one step of a route; a file that does not exist counts as none.
#[derive(Debug, Clone)]
pub struct StepFiles {
    pub pair: Pair,
    pub model: PathBuf,
    pub adapter: Option<PathBuf>,
    pub glossary: Option<PathBuf>,
    pub terms: Option<PathBuf>,
}

/// The provenance as JSON; `beams` `None` = those of each model. Whole models are read, so it takes some tenths of a second
/// – run it next to the translation or remember it. Its `id` alone tells whether two translations were made alike; threads,
/// the size of a batch, the processor and the version of the program are not in it.
pub fn provenance(
    route: &[StepFiles],
    beams: Option<usize>,
    memory: Option<&Path>,
    avoid: Option<&Path>,
) -> Result<Value, Error> {
    let models: Vec<Result<String, Error>> = std::thread::scope(|scope| {
        let hashes: Vec<_> = route
            .iter()
            .map(|step| scope.spawn(|| sha256_of(&step.model)))
            .collect();
        hashes
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Error::Invalid("SHA-256 failed".into())))
            })
            .collect()
    });
    // everything that can change the text, one value per line; the memory is not among it: it replaces whole sentences and
    // grows with every correction, which says nothing about the rest
    let arithmetic = match KernelPath::preferred().arithmetic() {
        Arithmetic::A => "a",
        Arithmetic::B => "b",
    };
    let mut settings = format!("iris provenance 1\nbehaviour {BEHAVIOUR}\narithmetic {arithmetic}\n");
    let mut steps = Vec::with_capacity(route.len());
    for (step, sha256) in route.iter().zip(models) {
        let sha256 = sha256?;
        let file = ModelFile::open(&step.model)?;
        let source = |key: &str| {
            let value = file.provenance().and_then(|p| p.get(key)).and_then(Value::as_str);
            value.map_or(Value::Null, |v| Value::String(v.to_string()))
        };
        let beams = match beams {
            Some(beams) => beams,
            None => MarianConfig::from_file(&file)?.search.beams,
        };
        let users = [&step.adapter, &step.glossary, &step.terms].map(|p| p.as_deref());
        let users = [optional(users[0])?, optional(users[1])?, optional(users[2])?];
        let _ = write!(settings, "{} {sha256} {beams}", step.pair);
        for file in &users {
            let _ = write!(settings, " {}", file.as_deref().unwrap_or("-"));
        }
        settings.push('\n');
        let mut object = Object::new();
        object.push("pair", step.pair.to_string());
        object.push("name", source("repo"));
        object.push("revision", source("revision"));
        object.push("sha256", sha256);
        object.push("beams", Value::Integer(beams as i64));
        for (name, file) in ["adapter", "glossary", "terms"].into_iter().zip(users) {
            object.push(name, file.map_or(Value::Null, Value::String));
        }
        steps.push(Value::Object(object));
    }
    let avoid = optional(avoid)?;
    let _ = writeln!(settings, "avoid {}", avoid.as_deref().unwrap_or("-"));
    let mut object = Object::new();
    object.push("id", Sha256::hex_of(settings.as_bytes()).to_ascii_uppercase());
    object.push("behaviour", Value::Integer(i64::from(BEHAVIOUR)));
    object.push("arithmetic", arithmetic.to_string());
    object.push("core", concat!("rust ", env!("CARGO_PKG_VERSION")).to_string());
    object.push("models", Value::Array(steps));
    object.push("avoid", avoid.map_or(Value::Null, Value::String));
    object.push("memory", optional(memory)?.map_or(Value::Null, Value::String));
    Ok(Value::Object(object))
}

fn sha256_of(path: &Path) -> Result<String, Error> {
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hash)?;
    Ok(hash.hex().to_ascii_uppercase())
}

fn optional(path: Option<&Path>) -> Result<Option<String>, Error> {
    path.filter(|p| p.is_file()).map(sha256_of).transpose()
}

//! Translates lines like `iris lines --no-memory --no-glossary`, to compare the two cores (`tools/native/compare.py`):
//! `lines --models <folder> --from ru --to sk [--greedy | --beams N] [--threads N] [--home <folder>]
//! [--avoid <file>] [--adapter <file>]`, `{"lines": […]}` or `[…]` on the
//! standard input, `{"format":1,"from":…,"to":…,"route":[…],"lines":[…]}` on the standard output.

use std::io::Read;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use iris_core::json::{self, Value};
use iris_core::sha256::Sha256;
use iris_core::{Adapter, AvoidedWords, Glossary, Packs, RouteTranslator, Terms, TranslationMemory};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let option = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let required = |name: &str| option(name).ok_or_else(|| format!("{name} is missing"));
    let number = |name: &str| option(name).map(|v| v.parse::<usize>().map_err(|_| format!("{name} needs a number")));
    let (from, to) = (required("--from")?, required("--to")?);
    let greedy = args.iter().any(|a| a == "--greedy");
    let beams = if greedy {
        Some(1)
    } else {
        number("--beams").transpose()?
    };
    let threads = number("--threads").transpose()?;
    let threads = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
        .max(1);

    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).map_err(|e| e.to_string())?;
    let input = json::parse(&input)?;
    let items = input
        .as_array()
        .or_else(|| input["lines"].as_array())
        .ok_or("no lines in the input")?;
    let lines = items
        .iter()
        .map(Value::as_str)
        .collect::<Option<Vec<&str>>>()
        .ok_or("a line is not text")?;

    let packs = Packs::new(required("--models")?);
    let route = packs
        .route(from, to)
        .ok_or_else(|| format!("no models for {from}-{to}"))?;
    let mut translator = RouteTranslator::load(&packs, route.clone()).map_err(|e| e.to_string())?;
    // the files of the user as IRIS keeps them: memory-ru-sk.jsonl, and for every step glossary-ru-cs.tsv, terms-ru-cs.tsv
    if let Some(home) = option("--home").map(Path::new) {
        let memory = home.join(format!("memory-{from}-{to}.jsonl"));
        translator.set_memory(TranslationMemory::open(&memory).map_err(|e| e.to_string())?);
        for pair in &route {
            let path = home.join(format!("glossary-{pair}.tsv"));
            if path.is_file() {
                translator.set_glossary(pair.clone(), Glossary::load(&path).map_err(|e| e.to_string())?);
            }
            let path = home.join(format!("terms-{pair}.tsv"));
            if path.is_file() {
                translator.set_terms(pair.clone(), Terms::load(&path).map_err(|e| e.to_string())?);
            }
        }
    }
    if let Some(path) = option("--avoid") {
        translator.set_avoid(AvoidedWords::load(Path::new(path)).map_err(|e| e.to_string())?);
    }
    if let Some(path) = option("--adapter") {
        let adapter = Adapter::load(Path::new(path)).map_err(|e| e.to_string())?;
        for pair in &route {
            let mut hash = Sha256::new();
            let mut file = std::fs::File::open(packs.path_of(pair)).map_err(|e| e.to_string())?;
            std::io::copy(&mut file, &mut hash).map_err(|e| e.to_string())?;
            let sha256 = hash.hex();
            if sha256 == adapter.base_sha256() {
                let step = translator.translator_mut(pair).ok_or("no translator")?;
                step.set_adapter(adapter.clone(), &sha256).map_err(|e| e.to_string())?;
            }
        }
    }

    // every thread takes the next lines until none is left; greedy takes a batch at once
    let step = if beams == Some(1) {
        iris_core::translator::BATCH
    } else {
        1
    };
    let next = AtomicUsize::new(0);
    let results = Mutex::new(vec![String::new(); lines.len()]);
    std::thread::scope(|scope| {
        let work = || -> Result<(), String> {
            loop {
                let start = next.fetch_add(step, Ordering::Relaxed);
                if start >= lines.len() {
                    return Ok(());
                }
                let end = (start + step).min(lines.len());
                let done = translator
                    .translate_texts(&lines[start..end], beams)
                    .map_err(|e| e.to_string())?;
                let mut results = results.lock().map_err(|_| "another thread failed")?;
                for (place, text) in results[start..end].iter_mut().zip(done) {
                    *place = text;
                }
            }
        };
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        threads
            .into_iter()
            .try_for_each(|t| t.join().map_err(|_| "a thread failed".to_string())?)
    })?;

    let route: Vec<String> = translator.route().iter().map(ToString::to_string).collect();
    println!(
        r#"{{"format":1,"from":{},"to":{},"route":{},"lines":{}}}"#,
        Value::from(from.as_str()),
        Value::from(to.as_str()),
        Value::from(route),
        Value::from(results.into_inner().map_err(|_| "a thread failed")?)
    );
    Ok(())
}

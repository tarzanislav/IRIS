//! Translates lines like `iris lines --no-memory --no-glossary`, to compare the two cores (`tools/native/compare.py`):
//! `lines --models <folder> --from ru --to sk [--greedy | --beams N] [--threads N] [--one-by-one] [--home <folder>]
//! [--avoid <file>] [--adapter <file>]`, `{"lines": […]}` or `[…]` on the
//! standard input, `{"format":1,"from":…,"to":…,"route":[…],"lines":[…]}` on the standard output.

use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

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

    if args.iter().any(|a| a == "--one-by-one") {
        // as in an application: one text after another, all the threads on one sentence
        let one = |line: &&str| translator.translate_all(&[line], beams, threads, &mut |_, _| true);
        let texts = lines
            .iter()
            .map(one)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let texts: Vec<String> = texts.into_iter().flatten().map(|t| t.text).collect();
        return answer(from, to, &translator, texts);
    }
    let translated = translator
        .translate_all(&lines, beams, threads, &mut |_, _| true)
        .map_err(|e| e.to_string())?;
    let translated: Vec<String> = translated.into_iter().map(|t| t.text).collect();
    answer(from, to, &translator, translated)
}

fn answer(from: &str, to: &str, translator: &RouteTranslator, lines: Vec<String>) -> Result<(), String> {
    let route: Vec<String> = translator.route().iter().map(ToString::to_string).collect();
    println!(
        r#"{{"format":1,"from":{},"to":{},"route":{},"lines":{}}}"#,
        Value::from(from),
        Value::from(to),
        Value::from(route),
        Value::from(lines)
    );
    Ok(())
}

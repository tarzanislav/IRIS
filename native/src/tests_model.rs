//! Translations are the same as in the C# code, to the bit: the kernels (every path that runs on this processor) against
//! `jadra-a.json` (C# with AVX2 + FMA) and `jadra-b.json` (C# with `DOTNET_EnableAVX2=0`, as the -compat release), logits,
//! tokens and scores of small models against `preklady.json`, a batch = one by one, 1 thread = N threads, the route.
//!
//! What does not depend on libm (dense layers, `Dot`, LayerNorm, the e^x of log-softmax) is compared to the bit everywhere.
//! What calls `expf`, `log`, `sin`, `cos`, `pow` (softmax, log-softmax, positions, and so the logits and scores of a model)
//! to the bit on Linux x64 (the golden files come from there, glibc); elsewhere with a tolerance of 1e-5 – the tokens must
//! agree everywhere.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::Error;
use crate::json::{self as own_json, Value};

use super::kernels::{self, exp_a, exp_b, Arithmetic, KernelPath};
use super::matrix::Matrix;
use super::search::{self, top};
use super::team;
use super::translator::{Origin, Packs, Pair, RouteTranslator, TranslatedText, Translator, Wishes};
use super::Id;

fn data(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata")).join(name)
}

fn json(name: &str) -> Value {
    own_json::parse(&std::fs::read(data(name)).expect("golden file")).expect("JSON")
}

/// The golden file of the kernels for the arithmetic of the path.
fn golden_kernels(path: KernelPath) -> Value {
    json(match path.arithmetic() {
        Arithmetic::A => "jadra-a.json",
        Arithmetic::B => "jadra-b.json",
    })
}

/// To the bit where the golden files come from (Linux x64, glibc); elsewhere another libm → tolerance.
const EXACT_LIBM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));
const TOLERANCE: f32 = 1e-5;

fn bits(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| f32::from_bits(v.as_u64().expect("bits") as u32))
        .collect()
}

fn numbers(value: &Value) -> Vec<Id> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_u64().expect("id") as Id)
        .collect()
}

/// An integer generator as in the C# generator (the same numbers in both, without libm).
fn lcg(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32 * scale
        })
        .collect()
}

fn matrix(int8: bool, rows: usize, columns: usize, seed: u32) -> Matrix {
    if !int8 {
        return Matrix::from_f32(lcg(rows * columns, seed, 0.4), rows, columns).expect("matrix");
    }
    let mut s = seed;
    let values: Vec<i8> = (0..rows * columns)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((s >> 8) % 255) as i32 - 127) as i8
        })
        .collect();
    let scales = lcg(rows, seed + 77, 0.01)
        .into_iter()
        .map(|v| v.abs() + 0.001)
        .collect();
    Matrix::from_i8(values, scales, rows, columns).expect("matrix")
}

/// Differences to the bit; `libm` = the result depends on libm (tolerance anywhere but on Linux x64).
fn compare(place: &str, ours: &[f32], golden: &[f32], libm: bool, errors: &mut Vec<String>) {
    if ours.len() != golden.len() {
        errors.push(format!("{place}: {} values, expected {}", ours.len(), golden.len()));
        return;
    }
    let different = ours
        .iter()
        .zip(golden)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if different == 0 {
        return;
    }
    let largest = ours
        .iter()
        .zip(golden)
        .map(|(a, b)| match (a.is_nan(), b.is_nan()) {
            (true, true) => 0.0,
            (false, false) => (a - b).abs(),
            // the tolerance does not let through a NaN on one side only (or infinity against a number)
            _ => f32::INFINITY,
        })
        .map(|r| if r.is_nan() { f32::INFINITY } else { r })
        .fold(0f32, f32::max);
    if !libm || EXACT_LIBM || largest > TOLERANCE {
        errors.push(format!(
            "{place}: {different} of {} values differ in bits (by at most {largest:e})",
            ours.len()
        ));
    }
}

#[test]
fn kernels_as_in_iris() {
    let mut errors = Vec::new();
    for path in KernelPath::available() {
        let z = golden_kernels(path);
        let c = path.name();
        assert_eq!(
            z["info"]["aritmetika"].as_str(),
            Some(if path.arithmetic() == Arithmetic::A { "A" } else { "B" })
        );
        for p in z["linear"].as_array().expect("array") {
            let (int8, inputs, outputs, n) = (
                p["int8"].as_bool().expect("int8"),
                p["vstupy"].as_u64().expect("inputs") as usize,
                p["vystupy"].as_u64().expect("outputs") as usize,
                p["n"].as_u64().expect("n") as usize,
            );
            let seed = p["seed"].as_u64().expect("seed") as u32;
            let m = matrix(int8, outputs, inputs, seed);
            let x = lcg(n * inputs, seed + 5000, 1.5);
            let b = p["bias"]
                .as_bool()
                .expect("bias")
                .then(|| lcg(outputs, seed + 9000, 0.5));
            let mut y = vec![0f32; n * outputs];
            m.linear(path, &x, n, b.as_deref(), &mut y);
            let place = format!("{c}: linear int8 {int8} {inputs}→{outputs} n {n} seed {seed}");
            compare(&place, &y, &bits(&p["y"]), false, &mut errors);
        }
        for p in z["dot"].as_array().expect("array") {
            let n = p["dlzka"].as_u64().expect("length") as usize;
            let (a, b) = (lcg(n, 300 + n as u32, 2.0), lcg(n, 700 + n as u32, 2.0));
            let golden = f32::from_bits(p["vysledok"].as_u64().expect("bits") as u32);
            compare(
                &format!("{c}: dot {n}"),
                &[kernels::dot(path, &a, &b)],
                &[golden],
                false,
                &mut errors,
            );
        }
        for p in z["layer_norm"].as_array().expect("array") {
            let width = p["sirka"].as_u64().expect("width") as usize;
            let eps = f32::from_bits(p["eps"].as_u64().expect("eps") as u32);
            let mut x = lcg(2 * width, 1100 + width as u32, 3.0);
            kernels::layer_norm(&mut x, 2, width, &lcg(width, 1200, 1.0), &lcg(width, 1300, 0.1), eps);
            compare(
                &format!("{c}: layer_norm {width}"),
                &x,
                &bits(&p["y"]),
                false,
                &mut errors,
            );
        }
        for (p, q) in z["softmax"]
            .as_array()
            .expect("array")
            .iter()
            .zip(z["log_softmax"].as_array().expect("array"))
        {
            let n = p["dlzka"].as_u64().expect("length") as usize;
            let mut x = lcg(n, 1500 + n as u32, 6.0);
            kernels::softmax(&mut x);
            compare(&format!("{c}: softmax {n}"), &x, &bits(&p["y"]), true, &mut errors);
            let mut l = lcg(n, 1600 + n as u32, 12.0);
            let lse = kernels::log_sum_exp(path, &l);
            kernels::log_softmax(path, &mut l);
            compare(&format!("{c}: log_softmax {n}"), &l, &bits(&q["y"]), true, &mut errors);
            let golden: u64 = q["lse"].as_str().expect("lse").parse().expect("bits");
            let golden = f64::from_bits(golden);
            if lse.to_bits() != golden.to_bits() && (EXACT_LIBM || (lse - golden).abs() > 1e-9) {
                errors.push(format!("{c}: log_sum_exp {n}: {lse} ≠ {golden}"));
            }
        }
        let x = bits(&z["exp"]["x"]);
        let e: Vec<f32> = x
            .iter()
            .map(|&v| match path.arithmetic() {
                Arithmetic::A => exp_a(v),
                Arithmetic::B => exp_b(v),
            })
            .collect();
        compare(&format!("{c}: e^x"), &e, &bits(&z["exp"]["y"]), false, &mut errors);
        let act = bits(&z["aktivacie_x"]);
        let mut s = act.clone();
        kernels::silu(&mut s);
        compare(&format!("{c}: silu"), &s, &bits(&z["silu"]), true, &mut errors);
        let mut r = act.clone();
        kernels::relu(&mut r);
        compare(&format!("{c}: relu"), &r, &bits(&z["relu"]), false, &mut errors);
        compare(
            &format!("{c}: positions"),
            &kernels::positions(12, 44),
            &bits(&z["pozicie"]),
            true,
            &mut errors,
        );
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

fn translator(file: &str, path: KernelPath) -> Translator {
    let mut p = Translator::load(&data(file)).expect("model");
    p.model_mut().set_path(path);
    p
}

/// Logits of the first step of the small models (A: `preklady.json` and
/// `jadra-a.json`, B: `jadra-b.json`).
#[test]
fn logits_of_small_models_as_in_iris() {
    let mut errors = Vec::new();
    for path in KernelPath::available() {
        let z = golden_kernels(path);
        for (i, m) in z["modely"].as_array().expect("array").iter().enumerate() {
            let name = m["subor"].as_str().expect("file");
            let p = translator(name, path);
            let source = p.tokenizer().encode("The film premiere is tonight.");
            let encoded = p.model().encode(&source).expect("encoder");
            let mut session = p.model().session();
            session.push(&Arc::new(encoded), 1);
            let logits = session
                .step(&[p.model().config().decoder_start_id])
                .expect("step")
                .to_vec();
            let place = format!("{} {name}", path.name());
            compare(
                &format!("{place}: logits"),
                &logits,
                &bits(&m["logity"]),
                true,
                &mut errors,
            );
            if path.arithmetic() == Arithmetic::A {
                let translations = &json("preklady.json")[i];
                assert_eq!(translations["subor"].as_str(), Some(name));
                assert_eq!(source, numbers(&translations["prvy_krok"]["zdroj"]));
                compare(
                    &format!("{place}: logits (preklady.json)"),
                    &logits,
                    &bits(&translations["prvy_krok"]["logity"]),
                    true,
                    &mut errors,
                );
            }
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

/// Greedy and beam: tokens exact everywhere, scores to the bit on Linux x64; A and B give the same tokens.
#[test]
fn translations_of_small_models_as_in_iris() {
    let mut errors = Vec::new();
    let translations = json("preklady.json");
    for path in KernelPath::available() {
        let z = golden_kernels(path);
        for (i, m) in z["modely"].as_array().expect("array").iter().enumerate() {
            let name = m["subor"].as_str().expect("file");
            let p = translator(name, path);
            let iris = &translations[i];
            for (sentence, iris_sentence) in m["vety"]
                .as_array()
                .expect("array")
                .iter()
                .zip(iris["vety"].as_array().expect("array"))
            {
                let text = sentence["text"].as_str().expect("text");
                for (kind, beams) in [("greedy", Some(1)), ("luc", None)] {
                    let v = p.run_model(text, beams).expect("translation");
                    let place = format!("{} {name} {kind} '{text}'", path.name());
                    if v.output != numbers(&sentence[kind]["ids"]) {
                        errors.push(format!(
                            "{place}: tokens {:?}, expected {}",
                            v.output, sentence[kind]["ids"]
                        ));
                    }
                    // A and B: the same tokens as C# with AVX2 (preklady.json)
                    if v.output != numbers(&iris_sentence[kind]["ids"]) {
                        errors.push(format!("{place}: other tokens than C# with AVX2"));
                    }
                    if path.arithmetic() == Arithmetic::A
                        && v.text != iris_sentence[kind]["text"].as_str().expect("text")
                    {
                        errors.push(format!("{place}: text '{}'", v.text));
                    }
                    let score = f32::from_bits(sentence[kind]["skore"].as_u64().expect("score") as u32);
                    compare(&format!("{place}: score"), &[v.score], &[score], true, &mut errors);
                }
            }
            // a sentence that is too long is translated in parts
            let (output, sentences) = p
                .translate_text(iris["text"]["vstup"].as_str().expect("input"), None, Wishes::default())
                .expect("text");
            if path.arithmetic() == Arithmetic::A {
                assert_eq!(output, iris["text"]["vystup"].as_str().expect("output"), "{name}");
            }
            let notes: Vec<Value> = sentences
                .iter()
                .map(|v| v.note.clone().map_or(Value::Null, Value::from))
                .collect();
            assert_eq!(Value::from(notes), iris["text"]["poznamky"], "{name}");
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

/// Sentences of different lengths side by side in one session, each replaced by the next as soon as it ends, give the same
/// to the bit as each alone – logits, greedy and beams, on one thread and with a team.
#[test]
fn side_by_side_equals_one_by_one() {
    let sentences = [
        "The film premiere is tonight.",
        "IRIS <film> festival",
        ">> Доброе утро.",
        "",
        "night night night",
    ];
    for path in KernelPath::available() {
        for name in ["mala-int8.iris", "mala-f32.iris"] {
            let p = translator(name, path);
            let m = p.model();
            let encode = |i: usize| m.encode(&p.tokenizer().encode(sentences[i])).expect("encoder");
            let vocabulary = m.config().vocab_size;
            let start = vec![m.config().decoder_start_id; sentences.len()];
            let logits = |numbers: std::ops::Range<usize>| {
                let mut session = m.session();
                numbers.clone().for_each(|i| session.push(&Arc::new(encode(i)), 1));
                let logits = session.step(&start[numbers]).expect("step");
                logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            for (i, row) in logits(0..sentences.len()).chunks(vocabulary).enumerate() {
                assert!(
                    row == logits(i..i + 1),
                    "{} {name}: logits of sentence {i}",
                    path.name()
                );
            }
            for beams in [1, 2, 4] {
                let search = |numbers: std::ops::Range<usize>, at_once: usize| {
                    let mut found = vec![None; numbers.len()];
                    let mut left = numbers.clone();
                    let mut next = || Ok(left.next().map(encode));
                    let mut done = |i: usize, h: search::Hypothesis| {
                        found[i] = Some((h.tokens, h.score.to_bits()));
                    };
                    search::search(m, beams, at_once, &mut next, &mut done, &|_| Ok(())).expect("search");
                    found
                };
                let alone: Vec<_> = (0..sentences.len()).flat_map(|i| search(i..i + 1, 1)).collect();
                assert!(alone.iter().all(Option::is_some));
                for at_once in [1, 2, 3, 8] {
                    let place = format!("{} {name}: {beams} beams, {at_once} at once", path.name());
                    assert_eq!(search(0..sentences.len(), at_once), alone, "{place}");
                    let team = team::with_team(3, || search(0..sentences.len(), at_once));
                    assert_eq!(team, alone, "{place}, a team");
                }
            }
        }
    }
}

/// A folder of test files (deleted at the end of the test).
struct TempFolder(PathBuf);

impl TempFolder {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("iris-core-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("folder");
        Self(p)
    }

    fn file(&self, name: &str, content: &[u8]) {
        std::fs::write(self.0.join(name), content).expect("write");
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn pairs(route: Option<Vec<Pair>>) -> Option<Vec<String>> {
    route.map(|t| t.iter().map(ToString::to_string).collect())
}

#[test]
fn route_as_in_iris() {
    let d = TempFolder::new("route");
    for name in [
        "opus-mt-tc-big-zle-zlw-ru-cs-int8.iris",
        "multislav-bidi-ces-slk-cs-sk-int8.iris",
        "opus-mt-tc-big-zle-en-ru-en-int8.iris",
        "nie-model.txt",
        "zly-xx-XX.iris",
    ] {
        d.file(name, b"");
    }
    let b = Packs::new(&d.0);
    let s = |v: &[&str]| Some(v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    assert_eq!(
        b.installed().iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["cs-sk", "ru-cs", "ru-en"]
    );
    assert_eq!(pairs(b.route("ru", "cs")), s(&["ru-cs"]));
    assert_eq!(pairs(b.route("ru", "sk")), s(&["ru-cs", "cs-sk"]));
    assert_eq!(pairs(b.route("ru", "en")), s(&["ru-en"]));
    assert_eq!(pairs(b.route("en", "sk")), None);
    assert_eq!(pairs(b.route("ru", "de")), None);
    // through English when Czech does not lead there; three models through cs and en
    d.file("en-de.iris", b"");
    assert_eq!(pairs(b.route("ru", "de")), s(&["ru-en", "en-de"]));
    d.file("sk-cs.iris", b"");
    d.file("cs-en.iris", b"");
    assert_eq!(pairs(b.route("sk", "de")), s(&["sk-cs", "cs-en", "en-de"]));
    // its own name comes before the name of a release
    d.file("ru-cs.iris", b"");
    assert_eq!(b.path_of(&Pair::new("ru", "cs")), d.0.join("ru-cs.iris"));
    assert_eq!(
        b.path_of(&Pair::new("cs", "sk")),
        d.0.join("multislav-bidi-ces-slk-cs-sk-int8.iris")
    );
    assert!(Pair::parse("en-sk").is_some());
    for bad in ["en", "en-en", "EN-sk", "en-sk-cs", "eng-sk", "e1-sk"] {
        assert!(Pair::parse(bad).is_none(), "{bad}");
    }
}

/// Small models as packs: mala-int8 is cs → sk (label >>slk<<), mala-f32 stands for en → cs.
fn small_packs(name: &str) -> TempFolder {
    let d = TempFolder::new(name);
    d.file("cs-sk.iris", &std::fs::read(data("mala-int8.iris")).expect("model"));
    d.file("en-cs.iris", &std::fs::read(data("mala-f32.iris")).expect("model"));
    d
}

#[test]
fn threads_keep_translation() {
    let d = small_packs("vlakna");
    let b = Packs::new(&d.0);
    let route = b.route("en", "sk").expect("route");
    assert_eq!(pairs(Some(route.clone())), Some(vec!["en-cs".into(), "cs-sk".into()]));
    let translator = RouteTranslator::load(&b, route).expect("packs");
    let rows: Vec<String> = [
        "The film premiere is tonight. IRIS festival!",
        "   ",
        "night night night",
        "",
        ">> Доброе утро.\nIRIS <film> festival",
        "Film film film.",
        "premiere",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for beams in [Some(1), None] {
        let one: Vec<String> = rows
            .iter()
            .map(|r| translator.translate(r, beams).expect("translation").text)
            .collect();
        assert_eq!(one[1], "   ");
        assert_eq!(one[3], "");
        // all the texts at once: greedy in shared batches
        let texts: Vec<&str> = rows.iter().map(String::as_str).collect();
        let plain = |texts: Vec<TranslatedText>| texts.into_iter().map(|t| t.text).collect::<Vec<_>>();
        assert_eq!(plain(translator.translate_texts(&texts, beams).expect("texts")), one);
        for threads in [None, Some(1), Some(3), Some(50)] {
            let mut calls = Vec::new();
            let mut progress = |done, total| {
                calls.push((done, total));
                true
            };
            let all = translator
                .translate_all(&texts, beams, threads, &mut progress)
                .expect("texts");
            assert_eq!(plain(all), one, "{threads:?} threads");
            assert_eq!(calls.last(), Some(&(texts.len(), texts.len())));
        }
        let stopped = translator.translate_all(&texts, None, Some(1), &mut |done, _| done < 3);
        assert!(matches!(stopped, Err(Error::Cancelled)));
        assert_eq!(
            translator
                .translate_all(&[], beams, None, &mut |_, _| true)
                .expect("nothing"),
            []
        );
        // several threads share one translator
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (translator, rows, one) = (&translator, &rows, &one);
                scope.spawn(move || {
                    for i in (0..rows.len()).map(|i| (i + thread) % rows.len()) {
                        assert_eq!(
                            translator.translate(&rows[i], beams).expect("translation").text,
                            one[i],
                            "thread {thread}"
                        );
                    }
                });
            }
        });
        // step by step along the route: en-cs, then cs-sk, sentence by sentence
        let mut sentence = "night night night".to_string();
        for pair in [Pair::new("en", "cs"), Pair::new("cs", "sk")] {
            let step = translator.translator(&pair).expect("model");
            let translated = step
                .translate_sentence(&sentence, beams, Wishes::default())
                .expect("translation");
            assert_eq!((translated.origin, translated.note), (Origin::Model, None));
            sentence = translated.translation;
        }
        assert_eq!(one[2], sentence);
    }
}

#[test]
fn top_as_in_iris() {
    assert_eq!(top(&[1.0, 3.0, 2.0, 3.0, 0.5], 3), [1, 3, 2]);
    assert_eq!(top(&[f32::NEG_INFINITY; 4], 2), [0, 1]);
    assert_eq!(top(&[1.0, 2.0], 4), [1, 0]);
    // NaN as in C#: nothing is greater than NaN, so 6 does not get in
    assert_eq!(top(&[5.0, f32::NAN, 6.0], 2), [0, 1]);
    assert!(top(&[1.0], 0).is_empty());
}

/// Passing over groups of eight changes nothing: the same as looking at the values one by one – with equal values, NaN,
/// infinities and a rest after the last group.
#[test]
fn top_of_long_rows_as_one_by_one() {
    fn one_by_one(values: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut best: Vec<(usize, f32)> = Vec::new();
        for (i, &v) in values.iter().enumerate() {
            if k == 0 || best.len() == k && v.partial_cmp(&best[k - 1].1) != Some(std::cmp::Ordering::Greater) {
                continue;
            }
            // from the end, as in C#: a NaN already in stops the way up
            let mut p = best.len().min(k - 1);
            while p > 0 && v > best[p - 1].1 {
                p -= 1;
            }
            best.truncate(k - 1);
            best.insert(p, (i, v));
        }
        best
    }
    let mut seed = 5u32;
    let mut number = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    let odd = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.0, -0.0];
    for round in 0..2000 {
        let length = (number() % 200) as usize;
        let spread = [3, 50, 1 << 20][round % 3];
        let mut values: Vec<f32> = (0..length).map(|_| (number() % spread) as f32).collect();
        for _ in 0..round % 3 {
            if length > 0 {
                values[number() as usize % length] = odd[number() as usize % odd.len()];
            }
        }
        let k = (number() % 17) as usize;
        let expected: Vec<usize> = one_by_one(&values, k).into_iter().map(|(i, _)| i).collect();
        assert_eq!(top(&values, k), expected, "round {round}");
    }
}

/// By hand, with the real packs of the IRIS 0.6.2 release (not in the repository):
/// `IRIS_CORE_MODELS=/folder/of/packs cargo test --release real_models -- --ignored`
#[test]
#[ignore = "needs the real packs (variable IRIS_CORE_MODELS)"]
fn real_models_translate_as_iris() {
    let folder = PathBuf::from(std::env::var("IRIS_CORE_MODELS").expect("IRIS_CORE_MODELS"));
    let b = Packs::new(Path::new(&folder));
    let expected = [
        (
            "cs",
            None,
            "Фильм начинается в восемь часов.",
            "Film začíná v osm hodin.",
        ),
        (
            "sk",
            None,
            "Фильм начинается в восемь часов.",
            "Film sa začína o ôsmej.",
        ),
        (
            "en",
            None,
            "Фильм начинается в восемь часов.",
            "The film begins at eight o'clock.",
        ),
        ("cs", None, ">> Доброе утро.", ">> Dobré ráno."),
        ("sk", None, ">> Доброе утро.", ">> Dobré ráno."),
        (
            "sk",
            Some(1),
            "Фильм начинается в восемь часов.",
            "Film začína o ôsmej.",
        ),
    ];
    let mut errors = Vec::new();
    for (target, beams, input, translation) in expected {
        let route = b.route("ru", target).expect("route");
        let translator = RouteTranslator::load(&b, route).expect("packs");
        let result = translator.translate(input, beams).expect("translation").text;
        eprintln!("ru → {target} ({}): {result}", KernelPath::preferred().name());
        if result != translation {
            errors.push(format!("ru → {target} '{input}': '{result}', expected '{translation}'"));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

/// A sentence too long for the model is translated in parts, and the translation can still be stopped while they run;
/// progress is told meanwhile.
#[test]
fn long_sentences_can_be_stopped() {
    let d = small_packs("dlha");
    let b = Packs::new(&d.0);
    let route = RouteTranslator::load(&b, vec![Pair::new("cs", "sk")]).expect("packs");
    let long = "film noc ".repeat(120);
    let texts = [long.as_str()];
    let mut calls = 0;
    let all = route.translate_all(&texts, None, Some(1), &mut |_, _| {
        calls += 1;
        true
    });
    assert!(
        all.is_ok() && calls > 10,
        "progress is told while the parts run: {calls} calls"
    );
    let mut asked = 0;
    let stopped = route.translate_all(&texts, None, Some(1), &mut |_, _| {
        asked += 1;
        false
    });
    assert!(
        matches!(stopped, Err(Error::Cancelled)) && asked == 1,
        "stopped at the first question: {asked}"
    );
}

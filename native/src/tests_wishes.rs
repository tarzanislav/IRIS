//! Terms, words to avoid and adapters; the same as `TermsTests.cs`. Whole translations with them are compared with the C#
//! core on the real packs (`tools/native/compare.py --search wishes`).

use std::collections::HashMap;
use std::path::PathBuf;

use crate::error::Error;

use super::adapter::Adapter;
use super::config::{EarlyStopping, SearchSettings};
use super::kernels::KernelPath;
use super::search::Decoder;
use super::sentencepiece::{PieceKind, SpmModel};
use super::translator::{Origin, Translator, Wishes};
use super::wishes::{contains_all, find, rows};
use super::words::{AvoidedWords, TermEntry, Terms};
use super::{Id, MarianTokenizer, ModelFile};

fn data(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata")).join(name)
}

fn term(source: &str, targets: &[&str]) -> TermEntry {
    TermEntry::new(vec![source.into()], targets.iter().map(|t| t.to_string()).collect()).expect("term")
}

/// A model whose logits are a function of the tokens of a hypothesis (−30 where it says nothing).
struct Scripted<F: Fn(&[Id]) -> Vec<(Id, f32)>> {
    history: Vec<Vec<Id>>,
    vocab: usize,
    script: F,
    logits: Vec<f32>,
}

impl<F: Fn(&[Id]) -> Vec<(Id, f32)>> Decoder for Scripted<F> {
    fn rows(&self) -> usize {
        self.history.len()
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn path(&self) -> KernelPath {
        KernelPath::Reference
    }
    fn step(&mut self, tokens: &[Id]) -> Result<&mut [f32], Error> {
        self.logits = vec![-30.0; self.history.len() * self.vocab];
        for (r, (history, &token)) in self.history.iter_mut().zip(tokens).enumerate() {
            history.push(token);
            for (id, value) in (self.script)(&history[1..]) {
                self.logits[r * self.vocab + id as usize] = value;
            }
        }
        Ok(&mut self.logits)
    }
    fn reorder(&mut self, parents: &[usize]) {
        self.history = parents.iter().map(|&p| self.history[p].clone()).collect();
    }
}

#[test]
fn the_model_chooses_the_form_and_its_place() {
    let spm = SpmModel::load(&data("tokenizer/nfkc.model")).expect("model");
    let mut vocabulary = vec![("</s>".to_string(), 0), ("<unk>".to_string(), 1)];
    for piece in spm.pieces.iter().filter(|p| p.kind == PieceKind::Normal) {
        vocabulary.push((piece.text.to_string(), vocabulary.len() as Id));
    }
    let vocab = vocabulary.len();
    let special = HashMap::from([("</s>".to_string(), 0)]);
    let tokenizer = MarianTokenizer::new(spm.clone(), spm, vocabulary, &special, 1, 0, None).expect("tokenizer");
    let settings = SearchSettings {
        beams: 4,
        max_length: 40,
        length_penalty: 1.0,
        early_stopping: EarlyStopping::Heuristic,
        bad_tokens: vec![1],
        forced_eos: vec![],
        renormalize: false,
        eos_id: 0,
        start_id: 0,
    };
    let [the, film, night] = ["the", "film", "night"].map(|word| {
        let mut ids = tokenizer.encode_target(word);
        ids.pop();
        assert!(!ids.contains(&1), "the test model knows {word}");
        ids
    });

    // the model says "the the the" and then ends; after the first "the" it would rather have "night" than "film", anywhere
    // else it wants neither
    let script = |history: &[Id]| {
        for word in [&the, &film, &night] {
            for i in 1..word.len() {
                if history.ends_with(&word[..i]) {
                    return vec![(word[i], 0.0)]; // a begun word goes on
                }
            }
        }
        let here = history == the;
        let next = if history.len() < 3 * the.len() { the[0] } else { 0 };
        vec![
            (film[0], if here { -4.0 } else { -9.0 }),
            (night[0], if here { -2.0 } else { -9.0 }),
            (next, 0.0),
        ]
    };
    let search = |rows: usize, terms: &[&TermEntry], avoid: Option<&AvoidedWords>| {
        let mut session = Scripted {
            history: vec![Vec::new(); rows],
            vocab,
            script,
            logits: Vec::new(),
        };
        let found = find(
            &mut session,
            &settings,
            &tokenizer,
            terms,
            avoid,
            3 * the.len() + 1,
            &|_| Ok(()),
        )
        .expect("search");
        found.map(|h| tokenizer.decode(&h.tokens))
    };

    let (either, other) = (&term("x", &["film", "night"]), &term("y", &["film"]));
    let text = search(rows(4, 1), &[either], None).expect("found");
    assert!(
        text.starts_with("the night") && !text.contains("film"),
        "the likelier form at its likelier place: {text}"
    );
    let both = search(rows(1, 2), &[either, other], None).expect("found");
    assert!(contains_all(&both, &[either, other]), "both terms: {both}");
    assert_eq!(
        search(6, &[&term("z", &["ЖЖЖ"])], None),
        None,
        "a form the model cannot write"
    );

    let words = AvoidedWords::new(&["nights", "nigh*"]).expect("words");
    let text = search(rows(4, 1), &[either], Some(&words)).expect("found");
    assert!(
        contains_all(&text, &[other]) && !words.stand_in(&text),
        "the other form: {text}"
    );
    assert_eq!(
        search(rows(4, 0), &[], Some(&words)).as_deref(),
        Some("the the the"),
        "the model's own way"
    );
    let film = AvoidedWords::new(&["film"]).expect("words");
    assert_eq!(
        search(rows(4, 1), &[other], Some(&film)),
        None,
        "wanted and avoided at once"
    );
    assert!(find(
        &mut Scripted {
            history: vec![Vec::new(); 4],
            vocab,
            script,
            logits: Vec::new()
        },
        &settings,
        &tokenizer,
        &[either; 9],
        None,
        3,
        &|_| Ok(())
    )
    .is_err());
}

#[test]
fn translator_wants_the_terms() {
    let translator = Translator::load(&data("mala-f32.iris")).expect("model");
    let sentence = "the night is new.";
    let translate = |sentence: &str, beams, terms: Option<&Terms>, avoid: Option<&AvoidedWords>| {
        translator
            .translate_sentence(
                sentence,
                beams,
                Wishes {
                    glossary: None,
                    terms,
                    avoid,
                },
            )
            .expect("translation")
    };
    let plain = translate(sentence, None, None, None);
    assert!(
        !plain.translation.contains("film"),
        "the random model does not say it on its own"
    );
    let terms = Terms::parse("night|nights\tfilm\n").expect("terms");
    let entries: Vec<&TermEntry> = terms.entries().iter().collect();
    for beams in [None, Some(1)] {
        let wanted = translate(sentence, beams, Some(&terms), None);
        assert!(contains_all(&wanted.translation, &entries), "{wanted:?}");
        assert_eq!((wanted.origin, &wanted.note), (Origin::Glossary, &None), "{wanted:?}");
        // the same in a batch
        let texts = [sentence, "the film is new.", sentence].map(str::to_string);
        let wishes = Wishes {
            terms: Some(&terms),
            ..Wishes::default()
        };
        let batch = translator
            .translate_sentences(&texts, beams, wishes, &|_| Ok(()))
            .expect("batch");
        assert_eq!((&batch[0], &batch[2]), (&wanted, &wanted));
        assert_eq!(
            batch[1],
            translate("the film is new.", beams, None, None),
            "without terms the model's own"
        );
    }

    let impossible = Terms::parse("night\tЖЖЖ").expect("terms");
    let left = translate(sentence, None, Some(&impossible), None);
    assert_eq!(
        (left.translation, left.origin),
        (plain.translation.clone(), Origin::Model)
    );
    assert!(left.note.is_some(), "it says that the term could not be had");

    let word = plain
        .translation
        .split(' ')
        .find(|w| !w.is_empty() && w.chars().all(char::is_alphabetic))
        .expect("word");
    let avoided = translate(
        sentence,
        None,
        None,
        Some(&AvoidedWords::new(&[format!("{word}*")]).expect("words")),
    );
    assert!(
        !avoided.translation.split(' ').any(|w| w == word) && avoided.note.is_none(),
        "{plain:?} → {avoided:?}"
    );
}

/// An adapter file for the first layers of the small model.
fn adapter(sha256: &str, inputs: usize, change: f32) -> Result<Adapter, Error> {
    let (a, b) = (vec![0.5f32; 2 * inputs], vec![change; 2 * 44]);
    let header = format!(
        r#"{{"format":1,"kind":"iris-adapter","config":{{"rank":2,"alpha":4,"base_sha256":"{sha256}","layers":["dec.0.self.v"]}},
        "tensors":[{{"name":"dec.0.self.v.lora_a","dtype":"f32","shape":[2,{inputs}],"offset":0,"length":{}}},
        {{"name":"dec.0.self.v.lora_b","dtype":"f32","shape":[44,2],"offset":{},"length":352}}]}}"#,
        8 * inputs,
        (8 * inputs).next_multiple_of(64)
    );
    let mut bytes = b"IRISMDL1".to_vec();
    bytes.extend((header.len() as u64).to_le_bytes());
    bytes.extend(header.as_bytes());
    for values in [a, b] {
        bytes.resize(bytes.len().next_multiple_of(64), 0);
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    Adapter::from_file(&ModelFile::from_bytes(bytes)?)
}

#[test]
fn an_adapter_changes_only_its_own_model() {
    let path = data("mala-f32.iris");
    let load = || Translator::load(&path).expect("model");
    let logits = |t: &Translator| {
        let encoded = t
            .model()
            .encode(&t.tokenizer().encode("the night is new."))
            .expect("encoder");
        let mut session = t.model().session();
        session.push(&std::sync::Arc::new(encoded), 1);
        session
            .step(&[t.model().config().decoder_start_id])
            .expect("step")
            .to_vec()
    };
    let plain = load();
    let mut nothing = load();
    nothing
        .set_adapter(adapter("AB", 44, 0.0).expect("adapter"), "ab")
        .expect("a zero adapter fits");
    assert_eq!(logits(&nothing), logits(&plain), "B = 0 changes nothing");
    let mut learned = load();
    learned
        .set_adapter(adapter("ab", 44, 0.25).expect("adapter"), "ab")
        .expect("adapter fits");
    assert_ne!(logits(&learned), logits(&plain));
    let mut other = load();
    assert!(
        other
            .set_adapter(adapter("ab", 44, 0.25).expect("adapter"), "cd")
            .is_err(),
        "of another model file"
    );
    assert!(
        other
            .set_adapter(adapter("ab", 43, 0.25).expect("adapter"), "ab")
            .is_err(),
        "another size"
    );
    assert_eq!(logits(&other), logits(&plain), "a refused adapter changes nothing");
    assert!(Adapter::load(&path).is_err(), "a model is not an adapter");
}

//! Reading and tokenization are the same as in the C# code: the golden files in `native/testdata` were written by the C#
//! code of IRIS 0.6.2 (see `native/testdata/README.md`); the SentencePiece tokenizer is compared with the real SentencePiece
//! (`tokenizer/expected.json`).

use std::collections::HashMap;
use std::path::PathBuf;

use crate::json::{self as own_json, Value};
use crate::sha256::Sha256;

use super::config::{Activation, EarlyStopping};
use super::model_file::ElementType;
use super::sentencepiece::{PieceKind, SpmModel, SpmTokenizer};
use super::sentences::{self, for_tests as characters};
use super::{Id, MarianConfig, MarianTokenizer, ModelFile};

fn data(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata")).join(name)
}

fn json(name: &str) -> Value {
    own_json::parse(&std::fs::read(data(name)).expect("golden file")).expect("JSON")
}

fn numbers(value: &Value) -> Vec<Id> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_u64().expect("id") as Id)
        .collect()
}

fn bits(values: &[f32]) -> Value {
    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>().into()
}

fn sha(bytes: &[u8]) -> String {
    Sha256::hex_of(bytes)
}

fn text(value: &Value) -> &str {
    value.as_str().expect("text")
}

#[test]
fn same_pieces_as_sentencepiece() {
    let mut errors = Vec::new();
    let mut count = 0;
    for (model, entries) in json("tokenizer/expected.json").as_object().expect("object").iter() {
        let tokenizer = SpmTokenizer::new(SpmModel::load(&data(&format!("tokenizer/{model}.model"))).expect("model"))
            .expect("tokenizer");
        for item in entries.as_array().expect("array") {
            let input = text(&item["text"]);
            let pieces: Vec<&str> = item["pieces"].as_array().expect("array").iter().map(text).collect();
            let ids = numbers(&item["ids"]);
            let result = tokenizer.encode(input);
            count += 1;
            let our_pieces: Vec<&str> = result.iter().map(|k| k.text.as_str()).collect();
            let our_ids: Vec<Id> = result.iter().map(|k| k.id).collect();
            if our_pieces != pieces || our_ids != ids {
                errors.push(format!(
                    "{model} '{input}': expected {pieces:?} {ids:?}, got {our_pieces:?} {our_ids:?}"
                ));
            }
            let back = tokenizer.decode_ids(&ids).expect("decoding");
            if back != text(&item["decoded"]) {
                errors.push(format!(
                    "{model} decoding '{input}': expected '{}', je '{back}'",
                    item["decoded"]
                ));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} of {count} differ:\n{}",
        errors.len(),
        errors.join("\n")
    );
    assert_eq!(count, 3 * 167);
}

#[test]
fn spm_model_is_read() {
    let model = SpmModel::load(&data("tokenizer/nfkc.model")).expect("model");
    assert_eq!(model.pieces.len(), 200);
    assert_eq!(model.model_type, 1);
    assert_eq!(model.normalization_name, "nmt_nfkc");
    assert!(model.rules.len() > 1000);
    assert_eq!(model.pieces[model.unk_id as usize].kind, PieceKind::Unknown);
    assert!(
        SpmModel::load(&data("tokenizer/bytes.model"))
            .expect("model")
            .byte_fallback
    );
    let user = SpmModel::load(&data("tokenizer/user.model")).expect("model");
    assert_eq!(
        user.pieces.iter().filter(|k| k.kind == PieceKind::UserDefined).count(),
        2
    );
    assert!(SpmModel::from_bytes(&[0x0A, 0xFF]).is_err(), "damaged file");
    assert!(SpmModel::from_bytes(&[]).is_err(), "model without pieces");
    let mut bpe = model.clone();
    bpe.model_type = 2;
    assert!(SpmTokenizer::new(bpe).is_err(), "only unigram");
}

/// Settings as the generator wrote them: whole numbers, floats as bits.
fn compare_config(k: &MarianConfig, o: &Value, place: &str) {
    let whole = |key: &str| o[key].as_u64().unwrap_or_else(|| panic!("{place}: {key}")) as usize;
    let ids = |key: &str| numbers(&o[key]);
    assert_eq!(
        (
            k.d_model,
            k.encoder_layers,
            k.decoder_layers,
            k.encoder_heads,
            k.decoder_heads
        ),
        (
            whole("d_model"),
            whole("encoder_layers"),
            whole("decoder_layers"),
            whole("encoder_heads"),
            whole("decoder_heads")
        ),
        "{place}"
    );
    assert_eq!(
        (k.encoder_ffn, k.decoder_ffn, k.vocab_size, k.max_positions),
        (
            whole("encoder_ffn"),
            whole("decoder_ffn"),
            whole("vocab_size"),
            whole("max_positions")
        ),
        "{place}"
    );
    let activation = match text(&o["activation"]) {
        "relu" => Activation::Relu,
        _ => Activation::Swish,
    };
    assert_eq!(k.activation, activation, "{place}");
    assert_eq!(Value::from(k.scale_embedding), o["scale_embedding"], "{place}");
    assert_eq!(Value::from(k.norm_epsilon.to_bits()), o["layer_norm_eps"], "{place}");
    assert_eq!(
        (
            k.pad_id as usize,
            k.eos_id as usize,
            k.unk_id as usize,
            k.decoder_start_id as usize
        ),
        (
            whole("pad_id"),
            whole("eos_id"),
            whole("unk_id"),
            whole("decoder_start_id")
        ),
        "{place}"
    );
    let special: HashMap<String, Id> = o["special_tokens"]
        .as_object()
        .expect("object")
        .iter()
        .map(|(t, id)| (t.to_string(), id.as_u64().expect("id") as Id))
        .collect();
    assert_eq!(k.special_tokens, special, "{place}");
    assert_eq!(k.target_token.as_deref(), o["target_token"].as_str(), "{place}");
    assert_eq!(k.pair.as_deref(), o["pair"].as_str(), "{place}");
    let g = &k.search;
    assert_eq!(
        (g.beams, g.max_length),
        (whole("num_beams"), whole("max_length")),
        "{place}"
    );
    assert_eq!(Value::from(g.length_penalty.to_bits()), o["length_penalty"], "{place}");
    let stopping = match text(&o["early_stopping"]) {
        "always" => EarlyStopping::Always,
        "never" => EarlyStopping::Never,
        _ => EarlyStopping::Heuristic,
    };
    assert_eq!(g.early_stopping, stopping, "{place}");
    assert_eq!(
        (g.bad_tokens.clone(), g.forced_eos.clone()),
        (ids("bad_tokens"), ids("forced_eos")),
        "{place}"
    );
    assert_eq!(Value::from(g.renormalize), o["renormalize"], "{place}");
    assert_eq!((g.eos_id, g.start_id), (k.eos_id, k.decoder_start_id), "{place}");
}

#[test]
fn config_as_in_iris() {
    for case in json("konfig.json").as_array().expect("array") {
        let description = text(&case["popis"]);
        let result = MarianConfig::from_json(case["konfig"].as_object().expect("object"));
        match (&case["vysledok"], result) {
            (Value::Null, Err(_)) => {}
            (Value::Null, Ok(k)) => {
                panic!("{description}: C# refused the settings, the core took them: {k:?}")
            }
            (_, Err(e)) => panic!("{description}: C# took the settings, the core refused them ({e})"),
            (o, Ok(k)) => compare_config(&k, o, description),
        }
    }
}

#[test]
fn model_file_as_in_iris() {
    for description in json("modely.json").as_array().expect("array") {
        let name = text(&description["subor"]);
        let bytes = std::fs::read(data(name)).expect("small model");
        assert_eq!(
            sha(&bytes),
            text(&description["sha256"]),
            "{name}: the file has changed (.gitattributes: binary)"
        );
        for file in [
            ModelFile::open(&data(name)).expect("open"),
            ModelFile::from_bytes(bytes.clone()).expect("from memory"),
        ] {
            assert_eq!(file.kind(), text(&description["druh"]));
            assert_eq!(file.header().get("format"), Some(&Value::from(1)));
            assert_eq!(
                Value::Object(file.provenance().expect("provenance").clone()),
                description["povod"]
            );
            compare_config(
                &MarianConfig::from_file(&file).expect("settings"),
                &description["konfig"],
                name,
            );

            let tensors = description["tenzory"].as_array().expect("array");
            assert_eq!(file.tensors().len(), tensors.len(), "{name}: number of tensors");
            for (info, o) in file.tensors().iter().zip(tensors) {
                let place = format!("{name} {}", info.name);
                assert_eq!(info.name, text(&o["nazov"]), "{place}: order");
                assert_eq!(info.kind.name(), text(&o["typ"]), "{place}");
                let shape: Vec<usize> = numbers(&o["tvar"]).into_iter().map(|d| d as usize).collect();
                assert_eq!(info.shape, shape, "{place}");
                assert_eq!(
                    (Value::from(info.offset), Value::from(info.length)),
                    (o["posun"].clone(), o["dlzka"].clone()),
                    "{place}"
                );
                assert_eq!(
                    sha(&file.raw(&info.name).expect("tensor")),
                    text(&o["sha256"]),
                    "{place}"
                );
                let read: Vec<u8> = match info.kind {
                    ElementType::F32 => file
                        .f32(&info.name, &info.shape)
                        .expect("f32")
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                    ElementType::I8 => file
                        .i8(&info.name, &shape)
                        .expect("i8")
                        .iter()
                        .map(|&v| v as u8)
                        .collect(),
                    ElementType::U8 => panic!("{place}: u8 tensor"),
                };
                assert_eq!(sha(&read), text(&o["sha256"]), "{place}: values");
            }

            let blobs = description["bloby"].as_array().expect("array");
            assert_eq!(file.blobs().len(), blobs.len());
            for (info, o) in file.blobs().iter().zip(blobs) {
                assert_eq!(info.name, text(&o["nazov"]));
                let blob = file.blob(&info.name).expect("blob");
                assert_eq!(
                    (Value::from(blob.len()), sha(&blob)),
                    (o["dlzka"].clone(), text(&o["sha256"]).to_string())
                );
            }

            for m in description["matice"].as_array().expect("array") {
                let (rows, columns) = (
                    m["riadky"].as_u64().expect("rows") as usize,
                    m["stlpce"].as_u64().expect("columns") as usize,
                );
                let matrix = file.matrix(text(&m["nazov"]), rows, columns).expect("matrix");
                assert_eq!(Value::from(matrix.is_int8()), m["int8"]);
                let mut row = vec![0f32; columns];
                matrix.row(0, &mut row);
                assert_eq!(bits(&row), m["prvy"], "{name} {}: first row", m["nazov"]);
                matrix.row(rows - 1, &mut row);
                assert_eq!(bits(&row), m["posledny"], "{name} {}: last row", m["nazov"]);
            }
            assert!(file.f32("embed", &[1, 2]).is_err(), "wrong shape or type");
            assert!(file.f32("chyba", &[]).is_err(), "missing tensor");
            assert!(file.blob("chyba").is_err(), "missing blob");
        }
    }
}

/// A model file of a header and data (the data from a 64-byte boundary).
fn file_of(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = b"IRISMDL1".to_vec();
    bytes.extend((header.len() as u64).to_le_bytes());
    bytes.extend(header.as_bytes());
    bytes.resize(bytes.len().div_ceil(64) * 64, 0);
    bytes.extend(data);
    bytes
}

#[test]
fn model_file_rejects_damaged() {
    let tensors = r#""tensors":[{"name":"w","dtype":"f32","shape":[2,3],"offset":0,"length":24},
        {"name":"q","dtype":"i8","shape":[2,3],"offset":64,"length":6},{"name":"q.scale","dtype":"f32","shape":[2],"offset":128,"length":8}],
        "blobs":[{"name":"x","dtype":"u8","shape":[2],"offset":192,"length":2}]"#;
    let mut data = vec![0u8; 194];
    for (i, v) in [1.5f32, -2.0, 0.0, 3.25, 1e-7, f32::MAX].iter().enumerate() {
        data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    data[64..70].copy_from_slice(&[1, 255, 127, 0x81, 2, 3]);
    data[128..132].copy_from_slice(&0.5f32.to_le_bytes());
    data[132..136].copy_from_slice(&2.0f32.to_le_bytes());
    data[192..194].copy_from_slice(&[7, 250]);
    let good = file_of(
        &format!(r#"{{"format":1,"kind":"test","config":{{"d_model":3}},{tensors}}}"#),
        &data,
    );
    let file = ModelFile::from_bytes(good.clone()).expect("good file");
    assert_eq!(file.kind(), "test");
    assert_eq!(
        file.f32("w", &[2, 3]).expect("w"),
        [1.5, -2.0, 0.0, 3.25, 1e-7, f32::MAX]
    );
    assert_eq!(file.f32("w", &[]).expect("without a shape").len(), 6);
    assert!(file.f32("w", &[3, 2]).is_err(), "wrong shape");
    assert!(file.i8("w", &[]).is_err(), "wrong type");
    assert_eq!(file.i8("q", &[2, 3]).expect("q"), [1, -1, 127, -127, 2, 3]);
    let q = file.matrix("q", 2, 3).expect("int8 matrix");
    let mut row = [0f32; 3];
    q.row(1, &mut row);
    assert_eq!(row, [-254.0, 4.0, 6.0]);
    assert!(!file.matrix("w", 2, 3).expect("f32 matrix").is_int8());
    assert_eq!(file.blob("x").expect("blob"), [7, 250]);
    assert!(MarianConfig::from_file(&file).is_err(), "not of kind marian");

    let bad = |header: String, data: &[u8], co: &str| {
        assert!(ModelFile::from_bytes(file_of(&header, data)).is_err(), "{co}");
    };
    bad(format!(r#"{{"format":2,{tensors}}}"#), &data, "format 2");
    bad(format!(r#"{{"format":1.0,{tensors}}}"#), &data, "format 1.0");
    bad(format!(r#"{{{tensors}}}"#), &data, "no format");
    bad(
        format!(r#"{{"format":1,{tensors}}}"#),
        &data[..193],
        "blob past the data",
    );
    bad(
        r#"{"format":1,"tensors":[{"name":"w","dtype":"f32","shape":[2,3],"offset":0,"length":23}]}"#.into(),
        &data,
        "wrong length",
    );
    bad(
        r#"{"format":1,"tensors":[{"name":"w","dtype":"f16","shape":[2],"offset":0,"length":4}]}"#.into(),
        &data,
        "unknown type",
    );
    bad(
        r#"{"format":1,"tensors":[{"name":"","dtype":"f32","shape":[1],"offset":0,"length":4}]}"#.into(),
        &data,
        "no name",
    );
    bad(
        r#"{"format":1,"tensors":[{"name":"w","dtype":"f32","shape":[-1],"offset":0,"length":4}]}"#.into(),
        &data,
        "negative shape",
    );
    bad(r#"[1,2]"#.into(), &data, "header is not an object");
    bad(r#"{"format":1"#.into(), &data, "damaged JSON");
    assert!(
        ModelFile::from_bytes(b"not a model file at all".to_vec()).is_err(),
        "another file"
    );
    assert!(ModelFile::from_bytes(b"IRISMDL1".to_vec()).is_err(), "short file");
    let mut long = good.clone();
    long[8..16].copy_from_slice(&(good.len() as u64).to_le_bytes());
    assert!(ModelFile::from_bytes(long).is_err(), "header longer than the file");
    let mut zeroed = good;
    zeroed[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert!(ModelFile::from_bytes(zeroed).is_err(), "empty header");
}

/// The Marian tokenizer described in marian.json: of an .iris file, or of a SentencePiece model and a vocabulary.
fn tokenizer_of(source: &Value) -> MarianTokenizer {
    if let Some(name) = source["iris"].as_str() {
        let file = ModelFile::open(&data(name)).expect("small model");
        let config = MarianConfig::from_file(&file).expect("settings");
        return MarianTokenizer::from_file(&file, &config).expect("tokenizer");
    }
    let spm = SpmModel::load(&data(text(&source["spm"]))).expect("model");
    let vocabulary = source["slovnik"]
        .as_array()
        .expect("array")
        .iter()
        .map(|p| (text(&p[0]).to_string(), p[1].as_u64().expect("id") as Id))
        .collect();
    let special: HashMap<String, Id> = source["specialne"]
        .as_object()
        .expect("object")
        .iter()
        .map(|(t, id)| (t.to_string(), id.as_u64().expect("id") as Id))
        .collect();
    let (unk, eos) = (
        source["unk"].as_u64().expect("unk") as Id,
        source["eos"].as_u64().expect("eos") as Id,
    );
    MarianTokenizer::new(
        spm.clone(),
        spm,
        vocabulary,
        &special,
        unk,
        eos,
        source["znacka"].as_str(),
    )
    .expect("tokenizer")
}

#[test]
fn marian_tokenizer_as_in_iris() {
    let mut errors = Vec::new();
    let mut count = 0;
    for t in json("marian.json").as_array().expect("array") {
        let name = text(&t["nazov"]);
        let tokenizer = tokenizer_of(&t["zdroj"]);
        for p in t["texty"].as_array().expect("array") {
            let input = text(&p["text"]);
            count += 1;
            let ids = tokenizer.encode(input);
            if ids != numbers(&p["ids"]) {
                errors.push(format!(
                    "{name} '{input}': expected {:?}, got {ids:?}",
                    numbers(&p["ids"])
                ));
            }
            let target = tokenizer.encode_target(input);
            if target != numbers(&p["ciel"]) {
                errors.push(format!(
                    "{name} target '{input}': expected {:?}, got {target:?}",
                    numbers(&p["ciel"])
                ));
            }
            let back = tokenizer.decode(&numbers(&p["ciel"]));
            if back != text(&p["spat"]) {
                errors.push(format!("{name} back '{input}': expected '{}', je '{back}'", p["spat"]));
            }
        }
        for d in t["dekoduj"].as_array().expect("array") {
            count += 1;
            let back = tokenizer.decode(&numbers(&d["ids"]));
            if back != text(&d["text"]) {
                errors.push(format!(
                    "{name} decoding {:?}: expected '{}', je '{back}'",
                    numbers(&d["ids"]),
                    d["text"]
                ));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} of {count} differ:\n{}",
        errors.len(),
        errors.join("\n")
    );

    // the source ids of the golden translations come from the same tokenizer
    for p in json("preklady.json").as_array().expect("array") {
        let tokenizer =
            tokenizer_of(&own_json::parse(format!(r#"{{"iris":{}}}"#, p["subor"]).as_bytes()).expect("JSON"));
        for v in p["vety"].as_array().expect("array") {
            assert_eq!(
                tokenizer.encode(text(&v["text"])),
                numbers(&v["zdroj"]),
                "{}",
                v["text"]
            );
        }
    }
}

#[test]
fn target_label_as_in_iris() {
    let t = json("marian.json");
    let description = t
        .as_array()
        .expect("array")
        .iter()
        .find(|t| t["nazov"].as_str() == Some("nfkc-znacka"))
        .expect("nfkc-znacka");
    let tokenizer = tokenizer_of(&description["zdroj"]);
    assert_eq!(tokenizer.target_token(), Some(">>slk<<"));
    let slk = tokenizer.encode(">>slk<<")[0];
    let ces = tokenizer.encode(">>ces<< film")[0];
    assert_ne!(slk, ces);
    // ">>" of subtitles (another speaker) is text: the target label is not lost
    for subtitle in [
        ">> film",
        ">>film",
        "  >> film",
        ">> film << night",
        ">>xx<< film",
        ">>",
        ">> Доброе утро.",
    ] {
        let ids = tokenizer.encode(subtitle);
        assert_eq!(ids[0], slk, "label before '{subtitle}'");
        assert!(ids.len() > 2, "'{subtitle}' is text");
    }
    assert_eq!(tokenizer.encode("film")[0], slk);
    assert_eq!(
        tokenizer.encode(">>slk<< film"),
        tokenizer.encode("film"),
        "own label not twice"
    );
    assert_eq!(
        tokenizer.encode(""),
        [slk, tokenizer.eos_id()],
        "an empty text gets the label too"
    );

    let spm = SpmModel::load(&data("tokenizer/nfkc.model")).expect("model");
    let special = HashMap::from([("</s>".to_string(), 0), ("<unk>".to_string(), 1)]);
    let vocabulary = vec![("</s>".to_string(), 0), ("<unk>".to_string(), 1)];
    assert!(
        MarianTokenizer::new(spm.clone(), spm, vocabulary, &special, 1, 0, Some(">>ces<<")).is_err(),
        "unknown label"
    );
}

#[test]
fn vocabulary_in_file_order() {
    use super::tokenizer::read_vocabulary;
    let vocabulary = read_vocabulary(br#"{"b": 1, "a": 0, "b": 2}"#).expect("vocabulary");
    assert_eq!(
        vocabulary,
        [("b".to_string(), 1), ("a".to_string(), 0), ("b".to_string(), 2)]
    );
    assert!(read_vocabulary(br#"{"a": -1}"#).is_err());
    assert!(read_vocabulary(br#"{"a": 1.5}"#).is_err());
    assert!(read_vocabulary(br#"[1]"#).is_err());
    assert!(read_vocabulary(br#"{"a": 1} x"#).is_err());
}

#[test]
fn sentences_as_in_iris() {
    let mut errors = Vec::new();
    let samples = json("vety.json");
    for v in samples.as_array().expect("array") {
        let input = text(&v["text"]);
        let expected: Vec<(String, bool)> = v["useky"]
            .as_array()
            .expect("array")
            .iter()
            .map(|u| (text(&u[0]).to_string(), u[1].as_bool().expect("bool")))
            .collect();
        let segments = sentences::split(input);
        let ours: Vec<(String, bool)> = segments.iter().map(|u| (u.text.clone(), u.sentence)).collect();
        if ours != expected {
            errors.push(format!("'{input}': expected {expected:?}, got {ours:?}"));
        }
        assert_eq!(
            segments.iter().map(|u| u.text.as_str()).collect::<String>(),
            input,
            "the segments give the text back"
        );
        let sentences = sentences::sentences(input);
        assert_eq!(sentences::join_segments(&segments, &sentences), input);
    }
    assert!(
        errors.is_empty(),
        "{} of {} differ:\n{}",
        errors.len(),
        samples.as_array().map_or(0, <[Value]>::len),
        errors.join("\n")
    );

    let segments = sentences::split("Ahoj. Ako sa máš?\nDobre.");
    assert_eq!(sentences::join_segments(&segments, &["A.", "B?", "C."]), "A. B?\nC.");
    assert_eq!(
        sentences::join_segments(&segments, &["A."]),
        "A. Ako sa máš?\nDobre.",
        "a missing translation = the original sentence"
    );
}

#[test]
fn character_classes_as_in_dotnet() {
    let samples = json("znaky.json");
    let mut errors = Vec::new();
    for range in samples["triedy"].as_array().expect("array") {
        let from = range["od"].as_u64().expect("od") as u32;
        for (i, class) in text(&range["triedy"]).chars().enumerate() {
            let code = from + i as u32;
            // a UTF-16 surrogate in .NET = a character outside the BMP in Rust (neither a space nor a letter nor a digit)
            let c = char::from_u32(code).unwrap_or('\u{1D400}');
            let ours = u32::from(characters::space(c))
                | u32::from(characters::upper(c)) << 1
                | u32::from(characters::letter(c)) << 2
                | u32::from(characters::digit(c)) << 3;
            if ours != class.to_digit(16).expect("hex") {
                errors.push(format!("U+{code:04X}: .NET {class}, here {ours:x}"));
            }
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    for pair in samples["ignore_case"].as_array().expect("array") {
        let (a, b) = (text(&pair[0]), text(&pair[1]));
        assert_eq!(Value::from(characters::equal_ignoring_case(a, b)), pair[2], "{a} = {b}");
    }
}

/// By hand, with the real packs of the IRIS 0.6.2 release (not in the repository, ~235 MB):
/// `IRIS_CORE_MODELS=/folder/of/packs cargo test --release real_models -- --ignored`
#[test]
#[ignore = "needs the real packs (variable IRIS_CORE_MODELS)"]
fn real_models_as_in_iris() {
    let folder = PathBuf::from(std::env::var("IRIS_CORE_MODELS").expect("IRIS_CORE_MODELS"));
    let mut errors = Vec::new();
    for description in json("skutocne.json").as_array().expect("array") {
        let name = text(&description["subor"]);
        let path = folder.join(name);
        let mut file_on_disk = std::fs::File::open(&path).expect(name);
        let mut hash = Sha256::new();
        std::io::copy(&mut file_on_disk, &mut hash).expect("read");
        let checksum = hash.hex();
        assert_eq!(checksum, text(&description["sha256"]), "{name}: another file");

        let file = ModelFile::open(&path).expect("open");
        let config = MarianConfig::from_file(&file).expect("settings");
        compare_config(&config, &description["konfig"], name);
        assert_eq!(Value::from(file.tensors().len()), description["tenzory"]);
        assert_eq!(
            Value::from(file.tensors().iter().map(|t| t.count()).sum::<u64>()),
            description["parametre"]
        );
        let list: String = file
            .tensors()
            .iter()
            .map(|t| {
                let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
                format!(
                    "{}|{}|{}|{}|{}\n",
                    t.name,
                    t.kind.name(),
                    shape.join(","),
                    t.offset,
                    t.length
                )
            })
            .collect();
        assert_eq!(
            sha(list.as_bytes()),
            text(&description["zoznam_sha256"]),
            "{name}: tensors"
        );
        let embed = file.matrix("embed", config.vocab_size, config.d_model).expect("embed");
        let mut row = vec![0f32; config.d_model];
        embed.row(config.eos_id as usize, &mut row);
        assert_eq!(
            bits(&row[..16]),
            description["embed_eos"],
            "{name}: vector of the end of sentence"
        );

        let tokenizer = MarianTokenizer::from_file(&file, &config).expect("tokenizer");
        assert_eq!(Value::from(tokenizer.vocab_size()), description["slovnik"]);
        for p in description["texty"].as_array().expect("array") {
            let input = text(&p["text"]);
            let ids = tokenizer.encode(input);
            if ids != numbers(&p["ids"]) {
                errors.push(format!(
                    "{name} '{input}': expected {:?}, got {ids:?}",
                    numbers(&p["ids"])
                ));
            }
            let back = tokenizer.decode(&tokenizer.encode_target(input));
            if back != text(&p["spat"]) {
                errors.push(format!("{name} back '{input}': expected '{}', je '{back}'", p["spat"]));
            }
        }
        eprintln!(
            "{name}: {} sentences the same as in C#",
            description["texty"].as_array().map_or(0, <[Value]>::len)
        );
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

//! The C interface (`include/iris_core.h`): open a route of models, translate a list of texts, close. Requests and answers
//! are JSON in UTF-8, so that they can grow without a new function. No panic of Rust leaves these functions. The interface
//! stays 0.x until both IRIS and Kometa use the core.
//!
//! open: `{"route":[{"pair":"ru-cs","model":"…","adapter":"…","glossary":"…","terms":"…"},…],"memory":"…","avoid":"…"}` –
//! everything but the route, its pairs and models may be missing or null; paths of files that do not exist are errors, only
//! the memory may not exist yet.
//!
//! translate: `{"texts":["…"],"beams":1,"threads":4}` (beams missing = the beams of each model) →
//! `{"texts":[{"text":"…","sentences":[{"source":"…","target":"…","origin":"model","note":null}]}]}`.
//!
//! run: `{"texts":["…"],"beams":1}` – the bare first model, one sentence per text →
//! `{"results":[{"text":"…","source":[…],"output":[…],"score_bits":…}]}`, to compare the core with others to the bit.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::json::{self, Object, Value};
use crate::sha256::Sha256;

use super::adapter::Adapter;
use super::memory::{Glossary, TranslationMemory};
use super::provenance::{provenance, StepFiles};
use super::translator::{Origin, Pair, RouteTranslator};
use super::words::{AvoidedWords, Terms};

/// Version of this interface: another first or second number means an incompatible change while it is 0.x.
const VERSION: &std::ffi::CStr =
    match std::ffi::CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(version) => version,
        Err(_) => c"?",
    };

const OK: c_int = 0;
/// The answer is `{"error":"…"}`.
const FAILED: c_int = 1;
const CANCELLED: c_int = 2;

/// Bytes the core has allocated; given back with [`iris_core_free`].
#[repr(C)]
pub struct IrisBytes {
    data: *mut u8,
    length: usize,
}

/// Called some times a second with (done, total, the pointer of the caller), one call at a time but from any thread: how much
/// of the work is done, counted in texts; 0 stops the translation.
pub type IrisProgress = Option<unsafe extern "C" fn(usize, usize, *mut c_void) -> c_int>;

/// "0.1.0" – a static text ending with a zero byte.
#[no_mangle]
pub extern "C" fn iris_core_version() -> *const c_char {
    VERSION.as_ptr()
}

/// [`crate::BEHAVIOUR`].
#[no_mangle]
pub extern "C" fn iris_core_behaviour() -> u32 {
    crate::BEHAVIOUR
}

/// Opens a route. On success `*handle` is set; on failure the answer has the error.
///
/// # Safety
/// `request` has `length` bytes; `handle` and `answer` can be written.
#[no_mangle]
pub unsafe extern "C" fn iris_core_open(
    request: *const u8,
    length: usize,
    handle: *mut *mut RouteTranslator,
    answer: *mut IrisBytes,
) -> c_int {
    if handle.is_null() || answer.is_null() {
        return FAILED;
    }
    // SAFETY: the caller promises that both can be written
    unsafe { handle.write(std::ptr::null_mut()) };
    let opened = guard(|| open(&unsafe { read(request, length) }?));
    match opened {
        Ok(translator) => {
            // SAFETY: as above
            unsafe {
                handle.write(Box::into_raw(Box::new(translator)));
                give(answer, String::new());
            }
            OK
        }
        // SAFETY: as above
        Err(e) => unsafe { fail(answer, &e) },
    }
}

/// What the translations of a route are made with ([`provenance`]). It opens nothing, so it can run next to a translation.
///
/// # Safety
/// `request` has `length` bytes; `answer` can be written.
#[no_mangle]
pub unsafe extern "C" fn iris_core_provenance(request: *const u8, length: usize, answer: *mut IrisBytes) -> c_int {
    if answer.is_null() {
        return FAILED;
    }
    // SAFETY: as the documentation of the function says
    match guard(|| provenance_of(&unsafe { read(request, length) }?)) {
        Ok(value) => {
            unsafe { give(answer, value.to_string()) };
            OK
        }
        Err(e) => unsafe { fail(answer, &e) },
    }
}

/// Translates texts. A handle may be used from several threads at once.
///
/// # Safety
/// `handle` comes from [`iris_core_open`] and is not closed meanwhile; `request` has `length` bytes; `answer` can be
/// written; `progress` may be called with `context` from any thread until the function returns.
#[no_mangle]
pub unsafe extern "C" fn iris_core_translate(
    handle: *const RouteTranslator,
    request: *const u8,
    length: usize,
    progress: IrisProgress,
    context: *mut c_void,
    answer: *mut IrisBytes,
) -> c_int {
    struct Context(*mut c_void);
    // SAFETY: the caller allows `progress` from any thread
    unsafe impl Send for Context {}
    impl Context {
        fn get(&self) -> *mut c_void {
            self.0
        }
    }
    let context = Context(context);
    // SAFETY: as the documentation of the function says
    let mut call = move |done, total| progress.is_none_or(|f| unsafe { f(done, total, context.get()) } != 0);
    unsafe { answer_of(handle, request, length, answer, |t, r| translate(t, r, &mut call)) }
}

/// The bare first model of the route, to compare cores.
///
/// # Safety
/// As [`iris_core_translate`].
#[no_mangle]
pub unsafe extern "C" fn iris_core_run(
    handle: *const RouteTranslator,
    request: *const u8,
    length: usize,
    answer: *mut IrisBytes,
) -> c_int {
    unsafe { answer_of(handle, request, length, answer, run) }
}

/// Closes a handle; null does nothing.
///
/// # Safety
/// `handle` comes from [`iris_core_open`], is used by nobody and is closed only once.
#[no_mangle]
pub unsafe extern "C" fn iris_core_close(handle: *mut RouteTranslator) {
    if !handle.is_null() {
        // SAFETY: made by Box::into_raw in iris_core_open
        let translator = unsafe { Box::from_raw(handle) };
        let _ = catch_unwind(AssertUnwindSafe(|| drop(translator)));
    }
}

/// Gives an answer back to the core; an empty one does nothing.
///
/// # Safety
/// `bytes` were written by a function of this interface and are given back only once.
#[no_mangle]
pub unsafe extern "C" fn iris_core_free(bytes: IrisBytes) {
    if !bytes.data.is_null() {
        // SAFETY: made by Box::into_raw in `give`
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(bytes.data, bytes.length)) });
    }
}

/// Runs a part of the core; a panic becomes an error.
fn guard<T>(work: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().map(String::as_str);
        let text = text
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown");
        Err(Error::Invalid(format!("an error inside the core: {text}")))
    })
}

unsafe fn answer_of(
    handle: *const RouteTranslator,
    request: *const u8,
    length: usize,
    answer: *mut IrisBytes,
    work: impl FnOnce(&RouteTranslator, &Value) -> Result<Value, Error>,
) -> c_int {
    if answer.is_null() {
        return FAILED;
    }
    let done = guard(|| {
        // SAFETY: the handle is from iris_core_open and still open, says the caller
        let translator = unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("the handle is null".into()))?;
        work(translator, &unsafe { read(request, length) }?)
    });
    match done {
        Ok(value) => {
            unsafe { give(answer, value.to_string()) };
            OK
        }
        Err(e) => unsafe { fail(answer, &e) },
    }
}

unsafe fn read(request: *const u8, length: usize) -> Result<Value, Error> {
    if request.is_null() {
        return Err(Error::Invalid("the request is null".into()));
    }
    // SAFETY: the request has `length` bytes, says the caller
    let bytes = unsafe { std::slice::from_raw_parts(request, length) };
    json::parse(bytes).map_err(|e| Error::Format(format!("the request is not JSON: {e}")))
}

unsafe fn give(answer: *mut IrisBytes, text: String) {
    let bytes = if text.is_empty() {
        IrisBytes {
            data: std::ptr::null_mut(),
            length: 0,
        }
    } else {
        let length = text.len();
        let data = Box::into_raw(text.into_bytes().into_boxed_slice()).cast::<u8>();
        IrisBytes { data, length }
    };
    // SAFETY: the answer can be written, says the caller
    unsafe { answer.write(bytes) };
}

unsafe fn fail(answer: *mut IrisBytes, error: &Error) -> c_int {
    let mut object = Object::new();
    object.push("error", error.to_string());
    unsafe { give(answer, Value::Object(object).to_string()) };
    if matches!(error, Error::Cancelled) {
        CANCELLED
    } else {
        FAILED
    }
}

/// An optional member of a request that is text.
fn text<'a>(value: &'a Value, name: &str) -> Result<Option<&'a str>, Error> {
    match &value[name] {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text)),
        _ => Err(Error::Format(format!("{name} is not text"))),
    }
}

fn number(value: &Value, name: &str) -> Result<Option<usize>, Error> {
    match &value[name] {
        Value::Null => Ok(None),
        n => n
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n >= 1)
            .map(Some)
            .ok_or_else(|| Error::Format(format!("{name} is not a whole number from 1"))),
    }
}

fn provenance_of(request: &Value) -> Result<Value, Error> {
    let path = |value: &Value, name: &str| Ok::<_, Error>(text(value, name)?.map(PathBuf::from));
    let steps = request["route"].as_array().unwrap_or_default();
    let route = steps.iter().map(|step| {
        Ok(StepFiles {
            pair: text(step, "pair")?
                .and_then(Pair::parse)
                .ok_or_else(|| Error::Format("a step without a pair".into()))?,
            model: path(step, "model")?.ok_or_else(|| Error::Format("a step without a model".into()))?,
            adapter: path(step, "adapter")?,
            glossary: path(step, "glossary")?,
            terms: path(step, "terms")?,
        })
    });
    let route = route.collect::<Result<Vec<_>, Error>>()?;
    let (memory, avoid) = (path(request, "memory")?, path(request, "avoid")?);
    provenance(&route, number(request, "beams")?, memory.as_deref(), avoid.as_deref())
}

fn open(request: &Value) -> Result<RouteTranslator, Error> {
    let steps = request["route"].as_array().filter(|r| !r.is_empty());
    let steps = steps.ok_or_else(|| Error::Format("the request has no route".into()))?;
    let mut route = Vec::new();
    let mut paths: HashMap<Pair, PathBuf> = HashMap::new();
    for step in steps {
        let pair = text(step, "pair")?
            .and_then(Pair::parse)
            .ok_or_else(|| Error::Format("a step without a pair".into()))?;
        let model = text(step, "model")?.ok_or_else(|| Error::Format(format!("{pair} without a model")))?;
        paths.insert(pair.clone(), PathBuf::from(model));
        route.push(pair);
    }
    let mut translator = RouteTranslator::from_files(route.clone(), &paths)?;
    let named = |path: &str, e: Error| Error::Format(format!("{path}: {e}"));
    for (step, pair) in steps.iter().zip(route) {
        if let Some(path) = text(step, "glossary")? {
            translator.set_glossary(
                pair.clone(),
                Glossary::load(Path::new(path)).map_err(|e| named(path, e))?,
            );
        }
        if let Some(path) = text(step, "terms")? {
            translator.set_terms(pair.clone(), Terms::load(Path::new(path)).map_err(|e| named(path, e))?);
        }
        if let Some(path) = text(step, "adapter")? {
            let adapter = Adapter::load(Path::new(path)).map_err(|e| named(path, e))?;
            let mut hash = Sha256::new();
            std::io::copy(&mut std::fs::File::open(&paths[&pair])?, &mut hash)?;
            let model = translator
                .translator_mut(&pair)
                .ok_or_else(|| Error::Invalid(format!("no model {pair}")))?;
            model.set_adapter(adapter, &hash.hex()).map_err(|e| named(path, e))?;
        }
    }
    if let Some(path) = text(request, "memory")? {
        translator.set_memory(TranslationMemory::open(Path::new(path)).map_err(|e| named(path, e))?);
    }
    if let Some(path) = text(request, "avoid")? {
        translator.set_avoid(AvoidedWords::load(Path::new(path)).map_err(|e| named(path, e))?);
    }
    Ok(translator)
}

fn texts(request: &Value) -> Result<Vec<&str>, Error> {
    let items = request["texts"]
        .as_array()
        .ok_or_else(|| Error::Format("the request has no texts".into()))?;
    let texts = items.iter().map(Value::as_str).collect::<Option<_>>();
    texts.ok_or_else(|| Error::Format("one of the texts is not text".into()))
}

fn translate(
    translator: &RouteTranslator,
    request: &Value,
    progress: &mut (dyn FnMut(usize, usize) -> bool + Send),
) -> Result<Value, Error> {
    let (beams, threads) = (number(request, "beams")?, number(request, "threads")?);
    let translated = translator.translate_all(&texts(request)?, beams, threads, progress)?;
    let texts: Vec<Value> = translated
        .into_iter()
        .map(|text| {
            let sentences: Vec<Value> = text
                .sentences
                .into_iter()
                .map(|s| {
                    let origin = match s.origin {
                        Origin::Model => "model",
                        Origin::Memory => "memory",
                        Origin::Glossary => "glossary",
                    };
                    let mut sentence = Object::new();
                    sentence.push("source", s.source);
                    sentence.push("target", s.translation);
                    sentence.push("origin", origin);
                    sentence.push("note", s.note.map_or(Value::Null, Value::from));
                    Value::Object(sentence)
                })
                .collect();
            let mut result = Object::new();
            result.push("text", text.text);
            result.push("sentences", sentences);
            Value::Object(result)
        })
        .collect();
    let mut answer = Object::new();
    answer.push("texts", texts);
    Ok(Value::Object(answer))
}

fn run(translator: &RouteTranslator, request: &Value) -> Result<Value, Error> {
    let model = translator.route().first().and_then(|pair| translator.translator(pair));
    let model = model.ok_or_else(|| Error::Invalid("the route is empty".into()))?;
    let beams = number(request, "beams")?;
    let mut results = Vec::new();
    for text in texts(request)? {
        let best = model.run_model(text, beams)?;
        let mut result = Object::new();
        result.push("text", best.text);
        result.push("source", best.source);
        result.push("output", best.output);
        result.push("score_bits", best.score.to_bits());
        results.push(Value::Object(result));
    }
    let mut answer = Object::new();
    answer.push("results", results);
    Ok(Value::Object(answer))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(name: &str) -> String {
        format!("{}/testdata/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    type Call<'a> = &'a dyn Fn(*mut IrisBytes) -> c_int;

    fn answer(call: Call) -> (c_int, Value) {
        let mut bytes = IrisBytes {
            data: std::ptr::null_mut(),
            length: 0,
        };
        let code = call(&mut bytes);
        let value = if bytes.data.is_null() {
            Value::Null
        } else {
            // SAFETY: an answer of the interface
            json::parse(unsafe { std::slice::from_raw_parts(bytes.data, bytes.length) }).expect("JSON")
        };
        // SAFETY: given back once
        unsafe { iris_core_free(bytes) };
        (code, value)
    }

    fn open_route(request: &str) -> (c_int, Value, *mut RouteTranslator) {
        let handle = std::cell::Cell::new(std::ptr::null_mut());
        // SAFETY: valid pointers
        let (code, value) =
            answer(&|out| unsafe { iris_core_open(request.as_ptr(), request.len(), handle.as_ptr(), out) });
        (code, value, handle.get())
    }

    extern "C" fn stop_at_once(_: usize, _: usize, calls: *mut c_void) -> c_int {
        // SAFETY: the test gives a counter
        unsafe { *calls.cast::<usize>() += 1 };
        0
    }

    #[test]
    fn a_program_in_c_can_translate() {
        // SAFETY: a static text
        let version = unsafe { std::ffi::CStr::from_ptr(iris_core_version()) };
        assert_eq!(version.to_str(), Ok(env!("CARGO_PKG_VERSION")));

        let path = Value::from(data("mala-int8.iris"));
        let (code, _, handle) = open_route(&format!(
            r#"{{"route":[{{"pair":"cs-sk","model":{path}}}],"memory":null}}"#
        ));
        assert!(code == OK && !handle.is_null());
        let request = r#"{"texts":["The film premiere is tonight.",""," night "],"beams":1,"threads":2}"#;
        let translate = |request: &str, progress: IrisProgress, context: *mut c_void| {
            // SAFETY: an open handle and valid pointers
            answer(&|out| unsafe {
                iris_core_translate(handle, request.as_ptr(), request.len(), progress, context, out)
            })
        };
        let (code, value) = translate(request, None, std::ptr::null_mut());
        assert_eq!(code, OK, "{value}");
        let texts = value["texts"].as_array().expect("texts");
        assert_eq!((texts.len(), &texts[1]["text"]), (3, &Value::from("")));
        let sentence = &texts[0]["sentences"][0];
        assert_eq!(
            (&sentence["target"], &sentence["origin"]),
            (&texts[0]["text"], &Value::from("model"))
        );

        let mut calls = 0usize;
        let (code, value) = translate(
            r#"{"texts":["a","b"],"threads":1}"#,
            Some(stop_at_once),
            (&raw mut calls).cast(),
        );
        assert_eq!((code, calls), (CANCELLED, 1), "{value}");

        let run = r#"{"texts":["The film premiere is tonight."],"beams":1}"#;
        // SAFETY: as above
        let (code, value) = answer(&|out| unsafe { iris_core_run(handle, run.as_ptr(), run.len(), out) });
        assert!(
            code == OK && value["results"][0]["score_bits"].as_u64().is_some(),
            "{value}"
        );

        for bad in [
            "",
            "{",
            "{}",
            r#"{"texts":[1]}"#,
            r#"{"texts":[],"beams":0}"#,
            r#"{"texts":[],"beams":"4"}"#,
        ] {
            let (code, value) = translate(bad, None, std::ptr::null_mut());
            assert!(code == FAILED && value["error"].as_str().is_some(), "{bad}: {value}");
        }
        // SAFETY: closed once; null is allowed
        unsafe {
            iris_core_close(handle);
            iris_core_close(std::ptr::null_mut());
        }
    }

    #[test]
    fn a_wrong_route_is_an_error() {
        let path = Value::from(data("mala-int8.iris"));
        for bad in [
            "null".to_string(),
            r#"{"route":[]}"#.into(),
            r#"{"route":[{"pair":"cs-sk"}]}"#.into(),
            r#"{"route":[{"pair":"cs-sk","model":"/no/such/file"}]}"#.into(),
            format!(r#"{{"route":[{{"pair":"cs","model":{path}}}]}}"#),
            format!(r#"{{"route":[{{"pair":"cs-sk","model":{path},"terms":"/no/such/file"}}]}}"#),
            format!(r#"{{"route":[{{"pair":"cs-sk","model":{path},"adapter":{path}}}]}}"#),
        ] {
            let (code, value, handle) = open_route(&bad);
            assert!(
                code == FAILED && handle.is_null() && value["error"].as_str().is_some(),
                "{bad}: {value}"
            );
        }
        assert!(guard::<()>(|| panic!("inside")).is_err_and(|e| e.to_string().contains("inside")));
    }
}

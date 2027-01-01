//! `iris-podpis` – the owner's program for the signing keys of the IRIS releases: makes them, backs them up, restores
//! them, signs the manifest of a release and checks a signed one. Started by the .bat files of tools/podpis/windows.
//!
//! The form of the signature is docs/dvojpodpis.md of tarzanislav/orchidea; the rules of the manifest and of the
//! record are those of tools/podpis/podpis.py, and skuska-program.py holds the two programs against each other.

mod commands;
mod files;
mod manifest;
mod owner;
mod pair;
mod public;
#[cfg(windows)]
#[path = "windows.rs"]
mod system;
#[cfg(not(windows))]
#[path = "trial.rs"]
mod system;

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

/// Something the owner must know: Slovak, and it says what to do. Never holds a secret.
#[derive(Debug)]
pub struct Problem(pub String);

pub type Outcome<T> = Result<T, Problem>;

pub fn refuse<T>(text: impl Into<String>) -> Outcome<T> {
    Err(Problem(text.into()))
}

/// Errors of the system with a sentence of ours in front of them.
pub trait Explain<T> {
    fn explain(self, text: impl FnOnce() -> String) -> Outcome<T>;
}

impl<T> Explain<T> for std::io::Result<T> {
    fn explain(self, text: impl FnOnce() -> String) -> Outcome<T> {
        self.map_err(|error| Problem(format!("{} ({error})", text())))
    }
}

/// A trial takes the folder `usb` in place of a stick and its answers from the standard input; its keys are marked and
/// a real run refuses them, and the other way round.
pub struct Mode {
    pub usb: Option<PathBuf>,
}

impl Mode {
    pub fn trial(&self) -> bool {
        self.usb.is_some()
    }
}

const USAGE: &str = "Nerozumiem zadaniu. Použitie:
  iris-podpis vytvorit <KLUCE-IRIS>                          vytvorí hlavný a záložný pár kľúčov
  iris-podpis zaloha   <KLUCE-IRIS>                          záloha hlavného páru na iný USB kľúč
  iris-podpis obnova   <KLUCE-IRIS>                          hlavný pár zo zálohy späť do počítača
  iris-podpis podpisat <KLUCE-IRIS> [--zalozny] [manifest]   podpíše vydanie
  iris-podpis overit   <priečinok> [--len-stiahnute] [--kluce release-keys.txt]
  iris-podpis odtlacok <release-keys.txt>
Skúška so skúšobnými kľúčmi: --skuska --usb <priečinok namiesto USB>";

#[derive(Default)]
struct Arguments {
    plain: Vec<PathBuf>,
    trial: bool,
    backup: bool,
    some: bool,
    usb: Option<PathBuf>,
    keys: Option<PathBuf>,
}

fn parse(arguments: impl Iterator<Item = OsString>) -> Option<Arguments> {
    let mut found = Arguments::default();
    let mut arguments = arguments;
    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--skuska") if !found.trial => found.trial = true,
            Some("--zalozny") if !found.backup => found.backup = true,
            Some("--len-stiahnute") if !found.some => found.some = true,
            Some("--usb") if found.usb.is_none() => found.usb = Some(arguments.next()?.into()),
            Some("--kluce") if found.keys.is_none() => found.keys = Some(arguments.next()?.into()),
            Some(text) if text.starts_with("--") => return None,
            _ => found.plain.push(argument.into()),
        }
    }
    (found.trial == found.usb.is_some()).then_some(found)
}

fn run(mut arguments: impl Iterator<Item = OsString>) -> Outcome<()> {
    let usage = || Problem(USAGE.into());
    let command = arguments.next().ok_or_else(usage)?;
    let Arguments {
        plain,
        trial,
        backup,
        some,
        usb,
        keys,
    } = parse(arguments).ok_or_else(usage)?;
    let mode = Mode { usb };
    if some && command != "overit" {
        return Err(usage());
    }
    match (command.to_str().unwrap_or(""), &plain[..], backup, &keys) {
        ("vytvorit", [folder], false, None) => commands::create(&mode, folder),
        ("zaloha", [folder], false, None) => commands::back_up(&mode, folder),
        ("obnova", [folder], false, None) => commands::restore(&mode, folder),
        ("podpisat", [folder], _, None) => commands::sign(&mode, folder, backup, None),
        ("podpisat", [folder, manifest], _, None) => commands::sign(&mode, folder, backup, Some(manifest)),
        ("overit", [folder], false, _) if !trial => commands::check(folder, keys.as_deref(), some),
        ("odtlacok", [file], false, None) if !trial => commands::show_fingerprint(file),
        _ => Err(usage()),
    }
}

fn main() -> ExitCode {
    // A crash would let Windows write the memory, keys and all, into a report: end quietly instead.
    std::panic::set_hook(Box::new(|information| {
        let place = information
            .location()
            .map_or(String::new(), |l| format!(" ({}:{})", l.file(), l.line()));
        let _ = writeln!(
            std::io::stdout(),
            "\nCHYBA: nečakaná chyba programu{place}. Napíš to vláknu IRIS."
        );
        std::process::exit(1);
    }));
    match run(std::env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Problem(text)) => {
            println!("\nCHYBA: {text}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Option<Arguments> {
        parse(text.split_whitespace().map(OsString::from))
    }

    #[test]
    fn a_trial_needs_its_folder_and_a_folder_needs_a_trial() {
        assert!(parsed("K --skuska").is_none() && parsed("K --usb U").is_none() && parsed("K --usb").is_none());
        assert!(parsed("K --skuska --skuska --usb U").is_none() && parsed("K --heslo x").is_none());
        let good = parsed("K --usb U --skuska --zalozny m.json").unwrap();
        assert!(good.trial && good.backup && good.plain.len() == 2 && good.usb == Some("U".into()));
    }

    #[test]
    fn wrong_commands_only_explain() {
        for text in [
            "",
            "x",
            "vytvorit",
            "vytvorit a b",
            "vytvorit a --zalozny",
            "overit",
            "odtlacok a b",
            "overit a --skuska --usb b",
            "podpisat a --len-stiahnute",
        ] {
            let Err(Problem(said)) = run(text.split_whitespace().map(OsString::from)) else {
                panic!("{text}")
            };
            assert_eq!(said, USAGE, "{text}");
        }
    }
}

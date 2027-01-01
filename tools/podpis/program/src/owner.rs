//! Talking with the owner: questions, and passwords that nobody sees.

use crate::{Explain, Mode, Outcome, refuse, system};
use orchidea_kryptografia::{rovnake, zotri};
use std::io::{self, Write};

/// A password or other secret bytes: overwritten when dropped, without `Debug`.
pub struct Secret(Vec<u8>);

impl Secret {
    pub fn new(bytes: Vec<u8>) -> Secret {
        Secret(bytes)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        zotri(&mut self.0);
    }
}

pub const SHORTEST_PASSWORD: usize = 16;

/// Random bytes of the system.
pub fn random<const N: usize>() -> Outcome<[u8; N]> {
    let mut bytes = [0; N];
    system::random(&mut bytes).explain(|| "Systém nedal náhodné čísla. Reštartuj počítač a začni znova.".into())?;
    Ok(bytes)
}

fn prompt(question: &str) {
    print!("{question}");
    let _ = io::stdout().flush();
}

fn line() -> Outcome<String> {
    // room in advance: a growing text would leave copies of a password behind
    let mut text = String::with_capacity(1024);
    let size = io::stdin()
        .read_line(&mut text)
        .explain(|| "Odpoveď sa nedá prečítať. Začni znova.".into())?;
    if size == 0 {
        return refuse("Chýba odpoveď. Spusti skript dvojklikom a odpovedaj v jeho okne.");
    }
    text.truncate(text.trim_end_matches(['\r', '\n']).len());
    Ok(text)
}

pub fn ask(question: &str) -> Outcome<String> {
    prompt(question);
    Ok(line()?.trim().to_string())
}

pub fn ask_password(mode: &Mode, question: &str) -> Outcome<Secret> {
    prompt(question);
    if mode.trial() {
        return line().map(|text| Secret::new(text.into_bytes()));
    }
    system::hidden_line().explain(|| "Heslo sa nedá prečítať. Spusti skript dvojklikom a píš ho v jeho okne.".into())
}

/// Why a new password cannot be taken.
fn weakness(password: &[u8]) -> Option<&'static str> {
    let mut kinds = [false; 256];
    password.iter().for_each(|&byte| kinds[usize::from(byte)] = true);
    if !password.iter().all(|byte| (b' '..=b'~').contains(byte)) {
        Some("Použi len znaky bez dĺžňov a mäkčeňov.")
    } else if password.len() < SHORTEST_PASSWORD {
        Some("Je krátke – treba aspoň 16 znakov.")
    } else if password.starts_with(b" ") || password.ends_with(b" ") {
        Some("Nesmie mať medzeru na začiatku ani na konci.")
    } else if kinds.iter().filter(|&&used| used).count() < 6 {
        Some("Je príliš jednoduché.")
    } else {
        None
    }
}

/// An index below `count`, every one equally likely.
fn pick(count: u8) -> Outcome<usize> {
    let limit = u8::MAX - u8::MAX % count;
    loop {
        let [byte] = random()?;
        if byte < limit {
            return Ok(usize::from(byte % count));
        }
    }
}

/// Seven words of two syllables, about 86 bits; no y, z or signs, which move with the layout of the keyboard.
fn suggestion() -> Outcome<Secret> {
    let mut text = Vec::with_capacity(40);
    for i in 0..14 {
        if i > 0 && i % 2 == 0 {
            text.push(b' ');
        }
        text.push(b"bdfghklmnprstv"[pick(14)?]);
        text.push(b"aeiou"[pick(5)?]);
    }
    Ok(Secret::new(text))
}

pub fn choose_password(mode: &Mode) -> Outcome<Secret> {
    println!("\nHESLO KĽÚČOV – najmenej {SHORTEST_PASSWORD} znakov. Pri písaní sa nezobrazuje.");
    println!("Návrh, ktorý práve vznikol (použi ho alebo si zvoľ vlastné):\n");
    println!("    {}\n", String::from_utf8_lossy(suggestion()?.bytes()));
    println!("Zapíš si heslo na papier TERAZ, aj s medzerami. Bez neho kľúče nikto nikdy neotvorí.");
    loop {
        let password = ask_password(mode, "Napíš heslo: ")?;
        if let Some(why) = weakness(password.bytes()) {
            println!("  {why} Znova.");
        } else if !rovnake(ask_password(mode, "Napíš heslo ešte raz: ")?.bytes(), password.bytes()) {
            println!("  Heslá sa nezhodujú. Znova od začiatku.");
        } else {
            if password
                .bytes()
                .iter()
                .any(|byte| !byte.is_ascii_alphabetic() && *byte != b' ' || b"yzYZ".contains(byte))
            {
                println!("  Pozor: y, z, číslice a znaky sú na inej klávesnici inde. Píš heslo vždy na rovnakej.");
            }
            return Ok(password);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_passwords_are_refused() {
        for bad in [
            "",
            "bado kelu nimo",
            "aaaaaaaaaaaaaaaaaaaa",
            " bado kelu nimo tefa",
            "bado kelu nimo tefa ",
            "bado kelu nimo tefá",
            "bado\tkelu nimo tefa",
        ] {
            assert!(weakness(bad.as_bytes()).is_some(), "{bad}");
        }
        assert!(weakness(b"bado kelu nimo tefa").is_none());
    }

    #[test]
    fn suggestions_are_good_and_new() {
        let (one, two) = (suggestion().unwrap(), suggestion().unwrap());
        assert_eq!(one.bytes().len(), 34);
        assert!(one.bytes() != two.bytes() && !one.bytes().iter().any(|byte| b"yz".contains(byte)));
        assert!((0..2000).all(|_| pick(5).unwrap() < 5));
    }
}

//! The public keys: `release-keys.txt`, its fingerprint for the paper, and the pairs in it.

use crate::pair::Pair;
use crate::{Outcome, refuse};
use orchidea_kryptografia::Odtlacok;
use orchidea_kryptografia::dvojpodpis::{self, TajneKluce, VerejneKluce};
use orchidea_kryptografia::sha2::Sha256;

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Bytes from small hexadecimal digits only.
pub fn from_hex(text: &str) -> Option<Vec<u8>> {
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let (pairs, []) = text.as_bytes().as_chunks::<2>() else {
        return None;
    };
    pairs
        .iter()
        .map(|[high, low]| Some(digit(*high)? << 4 | digit(*low)?))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicPair {
    pub p384: String,
    pub slhdsa: String,
}

impl PublicPair {
    pub fn of(keys: &TajneKluce) -> PublicPair {
        let (p384, slhdsa) = keys.verejne();
        PublicPair { p384, slhdsa }
    }

    fn keys(&self) -> VerejneKluce<'_> {
        VerejneKluce {
            p384: &self.p384,
            slhdsa: &self.slhdsa,
        }
    }

    /// True only when both signatures hold.
    pub fn verify(&self, context: &str, message: &[u8], signature: &[u8]) -> bool {
        std::str::from_utf8(signature)
            .is_ok_and(|signature| dvojpodpis::over(&self.keys(), context, message, signature).is_ok())
    }

    /// Ties a file with secret keys to its public ones.
    pub fn fingerprint(&self) -> String {
        hex(&Sha256::z(
            format!("p384={}\nslhdsa={}\n", self.p384, self.slhdsa).as_bytes(),
        ))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct PublicKeys {
    pub main: PublicPair,
    pub backup: PublicPair,
}

impl PublicKeys {
    pub fn get(&self, pair: Pair) -> &PublicPair {
        match pair {
            Pair::Main => &self.main,
            Pair::Backup => &self.backup,
        }
    }

    pub fn text(&self) -> String {
        let PublicKeys { main, backup } = self;
        format!(
            "p384-main={}\nslhdsa-main={}\np384-backup={}\nslhdsa-backup={}\n",
            main.p384, main.slhdsa, backup.p384, backup.slhdsa
        )
    }

    /// Exactly the form of `text`, four different keys, none of them the published trial key.
    pub fn parse(data: &[u8]) -> Outcome<PublicKeys> {
        let value = |line: Option<&str>, name: &str| Some(line?.strip_prefix(name)?.strip_prefix('=')?.to_string());
        let parsed = std::str::from_utf8(data).ok().and_then(|text| {
            let mut lines = text.split('\n');
            let main = PublicPair {
                p384: value(lines.next(), "p384-main")?,
                slhdsa: value(lines.next(), "slhdsa-main")?,
            };
            let backup = PublicPair {
                p384: value(lines.next(), "p384-backup")?,
                slhdsa: value(lines.next(), "slhdsa-backup")?,
            };
            let keys = PublicKeys { main, backup };
            let sound = [&keys.main, &keys.backup].iter().all(|pair| {
                dvojpodpis::skontroluj_kluce(&pair.keys()).is_ok() && !dvojpodpis::su_skusobne(&pair.keys())
            });
            let different = keys.main.p384 != keys.backup.p384 && keys.main.slhdsa != keys.backup.slhdsa;
            (sound && different && keys.text() == text).then_some(keys)
        });
        let Some(keys) = parsed else {
            return refuse(
                "Súbor s verejnými kľúčmi (release-keys.txt) nemá správny tvar – 4 riadky s vyplnenými kľúčmi. \
                 Vezmi jeho pôvodnú kópiu, je aj na USB so záložným párom.",
            );
        };
        Ok(keys)
    }
}

/// 32 digits to write on paper: the start of the SHA-256 of release-keys.txt.
pub fn fingerprint(data: &[u8]) -> String {
    hex(&Sha256::z(data)[..16])
        .as_bytes()
        .chunks(4)
        .map(String::from_utf8_lossy)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORED: &[u8] = include_bytes!("../../vzory/iris/release-keys-SKUSKA.txt");

    #[test]
    fn hexadecimal() {
        assert_eq!(from_hex("00ff1a"), Some(vec![0, 255, 26]));
        assert!(["0", "0G", "FF", " 0", "+1"].iter().all(|bad| from_hex(bad).is_none()));
    }

    #[test]
    fn the_file_has_one_form() {
        let keys = PublicKeys::parse(STORED).unwrap();
        assert_eq!((STORED.len(), keys.text().as_bytes()), (568, STORED));
        let text = keys.text();
        let trial = PublicPair {
            p384: dvojpodpis::SKUSOBNE_KLUCE.p384.into(),
            slhdsa: dvojpodpis::SKUSOBNE_KLUCE.slhdsa.into(),
        };
        for bad in [
            String::new(),
            text.trim_end().into(),
            format!("{text}\n"),
            format!("\u{feff}{text}"),
            text.replace('\n', "\r\n"),
            text.to_uppercase(),
            text.replace("main", "x")
                .replace("backup", "main")
                .replace('x', "backup"),
            text.replace(&keys.main.p384[2..4], "zz"),
            text.replace(&keys.main.p384, &format!("04{}", "1".repeat(192))),
            text.replace(&keys.main.p384, ""),
            PublicKeys {
                main: keys.main.clone(),
                backup: keys.main.clone(),
            }
            .text(),
            PublicKeys {
                main: trial,
                backup: keys.backup.clone(),
            }
            .text(),
        ] {
            assert!(PublicKeys::parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_fingerprint_is_the_start_of_the_sum() {
        assert_eq!(fingerprint(b"abc"), "ba78 16bf 8f01 cfea 4141 40de 5dae 2223");
    }

    /// The examples of ORCHIDEA (its own code, and an independent OpenSSL) and the one of podpis.py.
    #[test]
    fn stored_signatures() {
        let field = |text: &str, name: &str| {
            let start = text.find(&format!("\"{name}\": \"")).unwrap() + name.len() + 5;
            text[start..start + text[start..].find('"').unwrap()].replace("\\n", "\n")
        };
        let read = |text: &str| {
            let pair = PublicPair {
                p384: field(text, "p384"),
                slhdsa: field(text, "slhdsa"),
            };
            (
                pair,
                field(text, "kontext"),
                from_hex(&field(text, "sprava_hex")).unwrap(),
                field(text, "podpis"),
            )
        };
        let orchidea = read(include_str!("../../vzory/orchidea.json"));
        let openssl = read(include_str!("../../vzory/openssl.json"));
        for ((pair, context, message, signature), other) in [(&orchidea, &openssl.0), (&openssl, &orchidea.0)] {
            let holds = |pair: &PublicPair, context: &str, message: &[u8], signature: &str| {
                pair.verify(context, message, signature.as_bytes())
            };
            assert!(holds(pair, context, message, signature));
            assert!(!holds(pair, commands_context(), message, signature));
            assert!(!holds(pair, context, &[message, &b"\0"[..]].concat(), signature));
            assert!(!holds(pair, context, message, &signature.replace('\n', "\r\n")));
            assert!(!holds(
                &PublicPair {
                    p384: other.p384.clone(),
                    ..pair.clone()
                },
                context,
                message,
                signature
            ));
            assert!(!holds(
                &PublicPair {
                    slhdsa: other.slhdsa.clone(),
                    ..pair.clone()
                },
                context,
                message,
                signature
            ));
            assert!(!holds(
                &PublicPair {
                    slhdsa: String::new(),
                    ..pair.clone()
                },
                context,
                message,
                signature
            ));
        }
        let keys = PublicKeys::parse(STORED).unwrap();
        let manifest = include_bytes!("../../vzory/iris/manifest.json");
        let (main, backup) = (
            include_bytes!("../../vzory/iris/manifest.main.sig"),
            include_bytes!("../../vzory/iris/manifest.backup.sig"),
        );
        assert!(
            keys.main.verify(commands_context(), manifest, main)
                && keys.backup.verify(commands_context(), manifest, backup)
        );
        assert!(
            !keys.main.verify(commands_context(), manifest, backup)
                && !keys.backup.verify(commands_context(), manifest, main)
        );
    }

    fn commands_context() -> &'static str {
        crate::commands::CONTEXT
    }
}

//! A stored pair of secret keys.
//!
//! ```text
//! format=iris-podpisove-kluce-1
//! par=hlavny | zalozny
//! skuska=1                        only in a trial
//! sol=<32 bytes>
//! kroky=<steps of PBKDF2-HMAC-SHA-256>
//! nonce=<12 bytes>
//! odtlacok=<SHA-256 of the public keys>
//! data=<secret keys by AES-256-GCM, and its tag>
//! ```
//!
//! Everything above `data=` is authenticated with the keys, so neither the mark of a trial nor the number of steps can
//! be changed. On the computer the whole text is once more inside the protection of Windows ([`wrap`]); on a stick it
//! stands as it is.

use crate::owner::{Secret, random};
use crate::public::{PublicPair, from_hex, hex};
use crate::{Explain, Mode, Outcome, Problem, refuse, system};
use orchidea_kryptografia::aes::AesGcm;
use orchidea_kryptografia::dvojpodpis::{TAJNE_B, TajneKluce};
use orchidea_kryptografia::{pbkdf2, zotri};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pair {
    Main,
    Backup,
}

impl Pair {
    fn word(self) -> &'static str {
        match self {
            Pair::Main => "hlavny",
            Pair::Backup => "zalozny",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Pair::Main => "hlavný pár",
            Pair::Backup => "záložný pár",
        }
    }
}

const FORMAT: &str = "iris-podpisove-kluce-1";
const WRAPPED: &str = "iris-podpisove-kluce-v-pocitaci-1";
const STEPS: u32 = 1_000_000;
/// Fewer steps would make guessing cheap, absurdly many would only hang the program.
const ALLOWED_STEPS: std::ops::RangeInclusive<u32> = 600_000..=50_000_000;
/// No file of ours is larger.
pub const LARGEST: usize = 16 << 10;

pub struct Stored {
    header: String,
    pub pair: Pair,
    pub trial: bool,
    pub fingerprint: String,
    salt: [u8; 32],
    steps: u32,
    nonce: [u8; 12],
    data: Vec<u8>,
}

fn cipher(password: &Secret, salt: &[u8; 32], steps: u32) -> Option<AesGcm> {
    let mut key = [0; 32];
    pbkdf2::pbkdf2_sha256(password.bytes(), salt, steps, &mut key);
    let cipher = AesGcm::novy(&key);
    zotri(&mut key);
    cipher
}

/// The text of the file, encrypted with the password under a fresh salt and nonce.
pub fn lock(keys: &TajneKluce, pair: Pair, trial: bool, password: &Secret) -> Outcome<String> {
    let (salt, nonce) = (random::<32>()?, random::<12>()?);
    let header = format!(
        "format={FORMAT}\npar={}\n{}sol={}\nkroky={STEPS}\nnonce={}\nodtlacok={}\n",
        pair.word(),
        if trial { "skuska=1\n" } else { "" },
        hex(&salt),
        hex(&nonce),
        PublicPair::of(keys).fingerprint()
    );
    let mut data = keys.do_bajtov();
    let Some(cipher) = cipher(password, &salt, STEPS) else {
        zotri(&mut data);
        return refuse("Šifrovanie kľúčov zlyhalo. Nič som neuložil, napíš to vláknu IRIS.");
    };
    let tag = cipher.zasifruj(&nonce, header.as_bytes(), &mut data);
    Ok(format!("{header}data={}{}\n", hex(&data), hex(&tag)))
}

impl Stored {
    /// Exactly the form above; `None` for anything else.
    pub fn parse(data: &[u8]) -> Option<Stored> {
        let text = std::str::from_utf8(data).ok()?;
        let (header, last) = text.split_at(text.find("data=")?);
        let mut lines = header.strip_suffix('\n')?.split('\n').peekable();
        let mut value = |name: &str| {
            lines
                .next_if(|line| line.starts_with(name))
                .map(|line| &line[name.len()..])
        };
        let known = value("format=")? == FORMAT;
        let pair = match value("par=")? {
            "hlavny" => Pair::Main,
            "zalozny" => Pair::Backup,
            _ => return None,
        };
        let trial = match value("skuska=") {
            None => false,
            Some("1") => true,
            Some(_) => return None,
        };
        let salt = from_hex(value("sol=")?)?.try_into().ok()?;
        let steps_text = value("kroky=")?;
        let steps = steps_text
            .parse()
            .ok()
            .filter(|steps: &u32| steps.to_string() == steps_text)?;
        let nonce = from_hex(value("nonce=")?)?.try_into().ok()?;
        let fingerprint = value("odtlacok=")?.to_string();
        let data = from_hex(last.strip_prefix("data=")?.strip_suffix('\n')?)?;
        let whole = known
            && lines.next().is_none()
            && ALLOWED_STEPS.contains(&steps)
            && from_hex(&fingerprint)?.len() == 32
            && data.len() == TAJNE_B + 16;
        whole.then(|| Stored {
            header: header.into(),
            pair,
            trial,
            fingerprint,
            salt,
            steps,
            nonce,
            data,
        })
    }

    /// The right pair, and trial keys only in a trial.
    pub fn check(&self, mode: &Mode, pair: Pair) -> Outcome<()> {
        if self.pair != pair {
            return refuse(format!(
                "V súbore je {}, čakal som {}. Skontroluj, ktorý USB je zasunutý.",
                self.pair.name(),
                pair.name()
            ));
        }
        match (self.trial, mode.trial()) {
            (true, false) => refuse("Tieto kľúče sú zo skúšky. Na skutočné vydanie sa nesmú použiť."),
            (false, true) => refuse("Toto sú skutočné kľúče. Do skúšky nepatria, odlož ich."),
            _ => Ok(()),
        }
    }

    /// `None`: the password is wrong, or the file was changed – the cipher cannot tell one from the other.
    pub fn open(&self, password: &Secret) -> Option<TajneKluce> {
        let (data, tag) = self.data.split_at(TAJNE_B);
        let mut data = data.to_vec();
        let opened =
            cipher(password, &self.salt, self.steps)?.desifruj(&self.nonce, self.header.as_bytes(), &mut data, tag);
        let keys = opened.ok().and_then(|()| TajneKluce::z_bajtov(&data));
        zotri(&mut data);
        keys.filter(|keys| PublicPair::of(keys).fingerprint() == self.fingerprint)
    }
}

/// The file on the computer: the text of [`lock`] inside the protection of Windows.
pub fn wrap(text: &str) -> Outcome<String> {
    let closed = system::protect(text.as_bytes())
        .explain(|| "Windows kľúče nezašifroval. Reštartuj počítač a začni znova.".into())?;
    Ok(format!("format={WRAPPED}\n{}={}\n", system::LAYER, hex(&closed)))
}

/// Back from [`wrap`]: another user or another computer gets only the problem.
pub fn unwrap(data: &[u8]) -> Outcome<Vec<u8>> {
    let closed = std::str::from_utf8(data).ok().and_then(|text| {
        let line = text
            .strip_prefix("format=")?
            .strip_prefix(WRAPPED)?
            .strip_prefix('\n')?
            .strip_suffix('\n')?;
        from_hex(line.strip_prefix(system::LAYER)?.strip_prefix('=')?)
    });
    let Some(closed) = closed else {
        return Err(damaged("v počítači"));
    };
    system::unprotect(&closed).explain(|| {
        "Windows kľúč neotvoril – vytvoril ho iný používateľ alebo iný počítač. Obnov ho zo zálohy: KLUCE-OBNOVA.bat".into()
    })
}

pub fn damaged(place: &str) -> Problem {
    Problem(format!(
        "Súbor s kľúčmi {place} je poškodený. Nič nemaž a použi zálohu (hlavný pár obnoví KLUCE-OBNOVA.bat)."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn keys(seed: u8) -> TajneKluce {
        TajneKluce::z_nahody(&std::array::from_fn(|i| (i as u8).wrapping_mul(37) ^ seed))
    }

    fn password(text: &str) -> Secret {
        Secret::new(text.into())
    }

    const REAL: Mode = Mode { usb: None };

    fn trial() -> Mode {
        Mode {
            usb: Some("usb".into()),
        }
    }

    #[test]
    fn there_and_back() {
        let keys = keys(1);
        let text = lock(&keys, Pair::Main, false, &password("bado kelu nimo")).unwrap();
        assert!(!text.contains(&hex(&keys.do_bajtov()[..16])), "the keys are readable");
        assert_ne!(
            text,
            lock(&keys, Pair::Main, false, &password("bado kelu nimo")).unwrap(),
            "the salt repeats"
        );
        let stored = Stored::parse(text.as_bytes()).unwrap();
        assert_eq!((stored.pair, stored.trial, stored.steps), (Pair::Main, false, STEPS));
        assert_eq!(
            stored.open(&password("bado kelu nimo")).unwrap().do_bajtov(),
            keys.do_bajtov()
        );
        assert!(stored.open(&password("bado kelu nima")).is_none() && stored.open(&password("")).is_none());
        assert!(stored.check(&REAL, Pair::Main).is_ok());
        assert!(stored.check(&REAL, Pair::Backup).is_err(), "the wrong pair");
        assert!(stored.check(&trial(), Pair::Main).is_err(), "real keys in a trial");
    }

    #[test]
    fn a_trial_stays_a_trial() {
        let secret = password("bado kelu nimo");
        let text = lock(&keys(2), Pair::Backup, true, &secret).unwrap();
        let stored = Stored::parse(text.as_bytes()).unwrap();
        assert!(
            stored.trial && stored.check(&trial(), Pair::Backup).is_ok() && stored.check(&REAL, Pair::Backup).is_err()
        );
        // without its mark the file passes the check, but no longer opens
        let unmarked = Stored::parse(text.replace("skuska=1\n", "").as_bytes()).unwrap();
        assert!(unmarked.check(&REAL, Pair::Backup).is_ok() && unmarked.open(&secret).is_none());
        let renamed = Stored::parse(text.replace("par=zalozny", "par=hlavny").as_bytes()).unwrap();
        assert!(renamed.open(&secret).is_none());
    }

    #[test]
    fn changed_files() {
        let secret = password("bado kelu nimo");
        let text = lock(&keys(3), Pair::Main, false, &secret).unwrap();
        let steps = |count: &str| text.replace(&format!("kroky={STEPS}"), &format!("kroky={count}"));
        for bad in [
            String::new(),
            steps("599999"),
            steps("50000001"),
            steps("99999999999"),
            steps("+1000000"),
            steps("01000000"),
            text.replace("-1\n", "-2\n"),
            text.replace('\n', "\r\n"),
            text.replace("sol=", "sol =").clone(),
            text.replace("nonce=", "x=1\nnonce="),
            text.replace("odtlacok=", "skuska=1\nodtlacok="),
            text.replace("par=hlavny\n", "par=hlavny\nskuska=0\n"),
            text.replace("data=", "data=00"),
            text.trim_end().into(),
            format!("{text}\n"),
            format!("\u{feff}{text}"),
        ] {
            assert!(Stored::parse(bad.as_bytes()).is_none(), "{bad}");
        }
        // a lower but allowed number of steps, a changed digit of the salt, of the fingerprint and of the keys
        assert!(
            Stored::parse(steps("600000").as_bytes())
                .unwrap()
                .open(&secret)
                .is_none()
        );
        for name in ["sol=", "nonce=", "odtlacok=", "data="] {
            let mut changed = text.clone().into_bytes();
            let place = text.find(name).unwrap() + name.len();
            changed[place] = if changed[place] == b'0' { b'1' } else { b'0' };
            assert!(Stored::parse(&changed).unwrap().open(&secret).is_none(), "{name}");
        }
    }

    #[test]
    fn the_layer_of_the_computer() {
        let wrapped = wrap("obsah").unwrap();
        assert_eq!(unwrap(wrapped.as_bytes()).unwrap(), b"obsah");
        for bad in [
            String::new(),
            wrapped.replace("-1\n", "-2\n"),
            wrapped.replace(system::LAYER, "ina"),
            format!("{wrapped}\n"),
        ] {
            assert!(unwrap(bad.as_bytes()).is_err(), "{bad}");
        }
        let mut other = wrapped.into_bytes();
        let place = other.len() - 2;
        other[place] = if other[place] == b'0' { b'1' } else { b'0' };
        assert!(unwrap(&other).is_err(), "a file of another computer");
    }
}

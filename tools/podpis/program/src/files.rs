//! Files and places: nothing is ever written over, and a run that fails takes back only what it made itself.

use crate::manifest::Version;
use crate::owner::ask;
use crate::{Explain, Mode, Outcome, Problem, refuse, system};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf, Prefix};

pub const MAIN: &str = "iris-hlavny-kluc.dpapi";
pub const MAIN_COPY: &str = "iris-hlavny-kluc-zaloha.txt";
pub const BACKUP: &str = "iris-zalozny-kluc.txt";
pub const RECORD: &str = "posledny-podpis.txt";
const FOLDER: &str = "KLUCE-IRIS";

/// Trial keys get a name of their own, so that they cannot be taken for the keys of the releases.
pub fn public_name(mode: &Mode) -> &'static str {
    if mode.trial() {
        "release-keys-SKUSKA.txt"
    } else {
        "release-keys.txt"
    }
}

/// The name of a file for a message.
pub fn name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// A whole file of at most `largest` bytes.
pub fn read(path: &Path, largest: usize) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    fs::File::open(path)?.take(largest as u64 + 1).read_to_end(&mut data)?;
    if data.len() > largest {
        Err(io::Error::other("súbor je priveľký"))
    } else {
        Ok(data)
    }
}

const PAGES: usize = 64 << 10;
#[repr(align(4096))]
struct Pages([u8; PAGES]);

/// A small file as it stands on the disk or the stick. Windows would answer from its memory and a bad stick would not
/// show; reading around the memory asks for an aligned buffer and one read of whole sectors.
pub fn read_from_disk(path: &Path) -> io::Result<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        std::os::windows::fs::OpenOptionsExt::custom_flags(&mut options, FILE_FLAG_NO_BUFFERING);
    }
    let mut pages = Box::new(Pages([0; PAGES]));
    let size = options.open(path)?.read(&mut pages.0)?;
    if size == PAGES {
        Err(io::Error::other("súbor je priveľký"))
    } else {
        Ok(pages.0[..size].to_vec())
    }
}

/// What this run has made, so that a failure can be taken back.
#[derive(Default)]
pub struct Run {
    written: Vec<PathBuf>,
    moved: Vec<(PathBuf, PathBuf)>,
}

impl Run {
    /// A new file, never over another one, read back from the disk.
    pub fn write(&mut self, path: &Path, data: &[u8]) -> Outcome<()> {
        let failed = || {
            format!(
                "Súbor {} sa nedá zapísať. Skontroluj, či je na disku miesto a či sa dá naň písať.",
                name(path)
            )
        };
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(path).explain(failed)?;
        self.written.push(path.into());
        file.write_all(data).and_then(|()| file.sync_all()).explain(failed)?;
        drop(file);
        if read_from_disk(path).explain(failed)? != data {
            return refuse(format!(
                "Súbor {} sa po zápise prečítal inak. Vymeň USB alebo disk.",
                name(path)
            ));
        }
        Ok(())
    }

    /// Renames a file to `<name>.<word>-N`; nothing is deleted.
    pub fn move_aside(&mut self, path: &Path, word: &str) -> Outcome<String> {
        let new = (1..10_000)
            .map(|count| path.with_file_name(format!("{}.{word}-{count}", name(path))))
            .find(|new| new.symlink_metadata().is_err())
            .ok_or_else(|| Problem(format!("Súbor {} sa nedá odložiť, odložených je priveľa.", name(path))))?;
        fs::rename(path, &new).explain(|| {
            format!(
                "Súbor {} sa nedá premenovať. Zatvor programy, ktoré ho používajú.",
                name(path)
            )
        })?;
        self.moved.push((path.into(), new.clone()));
        Ok(name(&new))
    }

    /// Runs the steps; when they fail, removes the files they wrote and gives the renamed ones their names back.
    pub fn guard<T>(steps: impl FnOnce(&mut Run) -> Outcome<T>) -> Outcome<T> {
        let mut run = Run::default();
        steps(&mut run).map_err(|Problem(text)| match run.undo() {
            left if left.is_empty() => Problem(text),
            left => Problem(format!(
                "{text}\nOstali nedokončené súbory: {}. Presuň ich inam a začni znova.",
                left.join(", ")
            )),
        })
    }

    /// The names of what could not be taken back (a stick pulled out).
    fn undo(&self) -> Vec<String> {
        let written = self.written.iter().filter(|path| fs::remove_file(path).is_err());
        let mut left: Vec<String> = written.map(|path| name(path)).collect();
        for (old, new) in self.moved.iter().rev() {
            if old.symlink_metadata().is_ok() || fs::rename(new, old).is_err() {
                left.push(name(new));
            }
        }
        left
    }
}

/// Replaces a file at once, so that a stick pulled out leaves the old or the new one.
fn write_over(path: &Path, data: &[u8]) -> io::Result<()> {
    let new = path.with_file_name(format!("{}.nove", name(path)));
    let mut file = fs::File::create(&new)?;
    file.write_all(data)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&new, path)
}

// ---- the record of the last signature ----------------------------------------------------------------------------------

/// The last version signed by a pair and the sum of its manifest: an older one is never signed again.
#[derive(Debug, PartialEq, Eq)]
pub struct Record {
    pub version: Version,
    pub sha256: String,
}

impl Record {
    /// A version without a manifest: the same version is refused too.
    pub fn only(version: Version) -> Record {
        Record {
            version,
            sha256: "0".repeat(64),
        }
    }

    pub fn text(&self) -> String {
        format!("version={}\nsha256={}\n", self.version, self.sha256)
    }

    /// `None`: missing or damaged.
    pub fn read(folder: &Path) -> Option<Record> {
        let text = String::from_utf8(read(&folder.join(RECORD), 200).ok()?).ok()?;
        let (version, sum) = text.strip_prefix("version=")?.split_once("\nsha256=")?;
        let record = Record {
            version: Version::parse(version)?,
            sha256: sum.strip_suffix('\n')?.into(),
        };
        let whole = record.sha256.len() == 64 && crate::public::from_hex(&record.sha256).is_some();
        (whole && record.text() == text).then_some(record)
    }

    pub fn replace(&self, folder: &Path) -> Outcome<()> {
        write_over(&folder.join(RECORD), self.text().as_bytes()).explain(|| {
            format!("Záznam {RECORD} sa nedá zapísať. Nič som nepodpísal. Skontroluj, či sa dá na disk písať.")
        })
    }
}

// ---- places ------------------------------------------------------------------------------------------------------------

/// Why secret keys may not lie in this folder.
fn unfit(path: &Path) -> Option<String> {
    for part in path.components() {
        if let Component::Prefix(prefix) = part
            && matches!(prefix.kind(), Prefix::UNC(..) | Prefix::VerbatimUNC(..))
        {
            return Some("je na sieťovom disku".into());
        }
        let Component::Normal(part) = part else { continue };
        let lower = part.to_string_lossy().to_lowercase();
        if ["technik", "iris-dielna"].contains(&lower.as_str()) {
            return Some(format!(
                "leží v priečinku {}, ku ktorému má prístup Claude",
                part.to_string_lossy()
            ));
        }
        // the folders of the cloud drives, also the names which Google Drive gives its own in both languages
        let clouds = [
            "onedrive",
            "proton",
            "dropbox",
            "google drive",
            "googledrive",
            "my drive",
            "môj disk",
            "icloud",
        ];
        if clouds.iter().any(|cloud| lower.contains(cloud)) {
            return Some(format!(
                "leží v priečinku {}, ktorý sa kopíruje na internet",
                part.to_string_lossy()
            ));
        }
    }
    None
}

/// The folder of the keys, judged by the path as written and by the one it really leads to.
pub fn keys_folder(mode: &Mode, path: &Path) -> Outcome<PathBuf> {
    let place = std::path::absolute(path).explain(|| "Priečinok sa nedá nájsť.".into())?;
    let real = fs::canonicalize(&place).explain(|| format!("Priečinok {} sa nedá otvoriť.", place.display()))?;
    if !real.is_dir()
        || [&place, &real]
            .iter()
            .any(|p| !p.file_name().is_some_and(|name| name.eq_ignore_ascii_case(FOLDER)))
    {
        return refuse(format!(
            "Program aj skripty musia byť v priečinku s názvom {FOLDER}. Vytvor ho, presuň ich doň a začni znova."
        ));
    }
    if let Some(why) = unfit(&place).or_else(|| unfit(&real)) {
        return refuse(format!(
            "Priečinok {FOLDER} {why}. Presuň ho inam, napríklad priamo na disk C alebo D."
        ));
    }
    if mode.trial() {
        println!("*** SKÚŠKA – tieto kľúče sa NESMÚ použiť na skutočné vydanie ***");
    } else if !system::REAL {
        return refuse(
            "Skutočné kľúče vie chrániť len Windows. Tu sa dá program len skúšať: --skuska --usb <priečinok>",
        );
    }
    println!("Pamätaj: priečinok {FOLDER} nesmie byť v žiadnom priečinku pripojenom ku Claude.");
    Ok(place)
}

/// The drive of a path as a capital letter.
fn drive(path: &Path) -> Option<char> {
    let Component::Prefix(prefix) = path.components().next()? else {
        return None;
    };
    match prefix.kind() {
        Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => Some(char::from(letter).to_ascii_uppercase()),
        _ => None,
    }
}

/// The root of the stick whose letter the owner tells; `purpose` says which stick it is.
pub fn stick(mode: &Mode, keys: &Path, purpose: &str) -> Outcome<PathBuf> {
    let real =
        |path: &Path| fs::canonicalize(path).explain(|| format!("Priečinok {} sa nedá otvoriť.", path.display()));
    let keys = real(keys)?;
    if let Some(folder) = &mode.usb {
        let folder = real(folder)?;
        if !folder.is_dir() || folder.starts_with(&keys) || keys.starts_with(&folder) {
            return refuse("Priečinok za --usb musí byť mimo priečinka s kľúčmi.");
        }
        return Ok(folder);
    }
    println!("\nZasuň {purpose} a počkaj 5 sekúnd.");
    loop {
        let letter = ask("Napíš písmeno USB kľúča (napríklad E) a stlač Enter: ")?.to_ascii_uppercase();
        let letter = letter.trim_end_matches(['\\', ':']);
        let root = PathBuf::from(format!("{letter}:\\"));
        let &[letter @ b'A'..=b'Z'] = letter.as_bytes() else {
            println!("  Treba jedno písmeno. Nájdeš ho v Prieskumníkovi pri názve USB.");
            continue;
        };
        let letter = char::from(letter);
        if drive(&keys) == Some(letter) {
            println!("  Na disku {letter}: je priečinok {FOLDER}. Treba iný USB kľúč.");
        } else if !system::removable(letter) {
            let seen: Vec<String> = ('A'..='Z')
                .filter(|l| system::removable(*l))
                .map(|l| format!("{l}:"))
                .collect();
            let seen = if seen.is_empty() {
                "žiadny".into()
            } else {
                seen.join(", ")
            };
            println!("  {letter}: nie je USB kľúč (externý disk nestačí). Zasunuté USB kľúče: {seen}");
        } else if !root.is_dir() {
            println!("  USB {letter}: sa nedá otvoriť. Zasuň ho znova.");
        } else {
            return Ok(root);
        }
    }
}

/// Everything in a folder that belongs to the keys, also files put aside.
pub fn key_files(folder: &Path) -> Outcome<Vec<String>> {
    let unreadable = || format!("Obsah {} sa nedá prečítať. Zasuň USB znova.", folder.display());
    let mut found = Vec::new();
    for entry in fs::read_dir(folder).explain(unreadable)? {
        let name = entry.explain(unreadable)?.file_name();
        let lower = name.to_string_lossy().to_lowercase();
        if ["iris-hlavny-kluc", "iris-zalozny-kluc", "release-keys", RECORD]
            .iter()
            .any(|start| lower.starts_with(start))
        {
            found.push(name.to_string_lossy().into_owned());
        }
    }
    found.sort();
    Ok(found)
}

pub fn exists(folder: &Path, name: impl AsRef<OsStr>) -> bool {
    folder.join(name.as_ref()).symlink_metadata().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for a test, removed at its end.
    struct Temporary(PathBuf);

    impl Temporary {
        fn new(name: &str) -> Temporary {
            let path = std::env::temp_dir().join(format!("iris-podpis-{name}-{}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Temporary(path)
        }
    }

    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_failed_run_takes_back_only_its_own() {
        let folder = Temporary::new("run");
        let (old, other) = (folder.0.join("stary"), folder.0.join("iny"));
        fs::write(&old, "1").unwrap();
        fs::write(&other, "2").unwrap();
        let result = Run::guard(|run| {
            assert_eq!(run.move_aside(&old, "odlozeny")?, "stary.odlozeny-1");
            run.write(&old, b"3")?;
            run.write(&folder.0.join("novy"), &[7; 5000])?;
            run.write(&other, b"4")
        });
        assert!(result.is_err(), "a file was written over");
        let mut names: Vec<_> = fs::read_dir(&folder.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        assert_eq!(names, ["iny", "stary"]);
        assert_eq!(
            (fs::read(&old).unwrap(), fs::read(&other).unwrap()),
            (b"1".to_vec(), b"2".to_vec())
        );
    }

    #[test]
    fn the_record() {
        let folder = Temporary::new("record");
        assert_eq!(Record::read(&folder.0), None);
        let record = Record {
            version: Version::parse("0.7.10").unwrap(),
            sha256: "ab".repeat(32),
        };
        record.replace(&folder.0).unwrap();
        assert_eq!(Record::read(&folder.0), Some(record));
        Record::only(Version::NONE).replace(&folder.0).unwrap();
        let text = fs::read_to_string(folder.0.join(RECORD)).unwrap();
        assert_eq!(text, format!("version=0.0.0\nsha256={}\n", "0".repeat(64)));
        for bad in [
            "",
            "version=0.7.0\n",
            &text.replace('\n', "\r\n"),
            &format!("{text}\n"),
            &text.replace("0.0.0", "0.0"),
            &text.replace("00\n", "0g\n"),
        ] {
            fs::write(folder.0.join(RECORD), bad).unwrap();
            assert_eq!(Record::read(&folder.0), None, "{bad}");
        }
    }

    #[test]
    fn places_for_keys() {
        for bad in [
            "x/technik/KLUCE-IRIS",
            "x/Iris-Dielna/KLUCE-IRIS",
            "OneDrive - Skola/KLUCE-IRIS",
            "Proton Drive/a/KLUCE-IRIS",
            "DROPBOX/KLUCE-IRIS",
            "Google Drive/KLUCE-IRIS",
            "Môj disk/KLUCE-IRIS",
        ] {
            assert!(unfit(Path::new(bad)).is_some(), "{bad}");
        }
        assert!(unfit(Path::new("dokumenty/technika/KLUCE-IRIS")).is_none());
        #[cfg(windows)]
        assert!(
            unfit(Path::new(r"\\server\disk\KLUCE-IRIS")).is_some()
                && drive(Path::new(r"\\?\c:\KLUCE-IRIS")) == Some('C')
        );
        let folder = Temporary::new("places");
        let keys = folder.0.join(FOLDER);
        fs::create_dir(&keys).unwrap();
        let trial = Mode {
            usb: Some(folder.0.join("usb")),
        };
        assert!(keys_folder(&trial, &keys).is_ok() && keys_folder(&trial, &folder.0).is_err());
        assert_eq!(keys_folder(&Mode { usb: None }, &keys).is_ok(), system::REAL);
        assert!(stick(&trial, &keys, "").is_err(), "no such stick");
        for wrong in [keys.clone(), folder.0.clone()] {
            assert!(stick(&Mode { usb: Some(wrong) }, &keys, "").is_err());
        }
        fs::create_dir(folder.0.join("usb")).unwrap();
        assert!(stick(&trial, &keys, "").is_ok());
    }
}

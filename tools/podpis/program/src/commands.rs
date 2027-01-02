//! What the owner does with the keys.

use crate::files::{self, BACKUP, MAIN, MAIN_COPY, RECORD, Record, Run};
use crate::manifest::{self, Version, size_text};
use crate::owner::{Secret, ask, ask_password, choose_password, random};
use crate::pair::{self, Pair, Stored, damaged, lock, unwrap, wrap};
use crate::public::{PublicKeys, PublicPair, fingerprint, hex};
use crate::{Explain, Mode, Outcome, Problem, refuse};
use orchidea_kryptografia::dvojpodpis::{NAHODA_KLUCOV_B, TEXT_B, TajneKluce};
use orchidea_kryptografia::sha2::Sha256;
use orchidea_kryptografia::{Odtlacok, zotri};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// What a signature of a release is for; the signature of a new key is worth nothing for a release.
pub const CONTEXT: &str = "IRIS vydanie siete v1";
const TRIAL_CONTEXT: &str = "IRIS skuska kluca v1";

const LINE: &str = "======================================================================";

// ---- steps the commands share ------------------------------------------------------------------------------------------

/// Two new secret keys from the randomness of the system.
fn new_keys() -> Outcome<TajneKluce> {
    let mut seed = random::<NAHODA_KLUCOV_B>()?;
    let keys = TajneKluce::z_nahody(&seed);
    zotri(&mut seed);
    Ok(keys)
}

/// The main pair of the folder, still encrypted with the password; the text is what a backup holds.
fn main_pair(mode: &Mode, folder: &Path) -> Outcome<(Vec<u8>, Stored)> {
    let missing = || {
        format!(
            "V priečinku KLUCE-IRIS sa nedá otvoriť {MAIN}. Nové kľúče vytvorí KLUCE-VYTVORIT.bat, staré vráti KLUCE-OBNOVA.bat."
        )
    };
    let text = unwrap(&files::read(&folder.join(MAIN), pair::LARGEST).explain(missing)?)?;
    let stored = Stored::parse(&text).ok_or_else(|| damaged("v počítači"))?;
    stored.check(mode, Pair::Main)?;
    Ok((text, stored))
}

/// A pair on a stick.
fn pair_on_stick(mode: &Mode, path: &Path, pair: Pair) -> Outcome<(Vec<u8>, Stored)> {
    let missing = || {
        format!(
            "Na tomto USB sa nedá otvoriť {}. Zasuň USB, na ktorom je {}.",
            files::name(path),
            pair.name()
        )
    };
    let text = files::read(path, pair::LARGEST).explain(missing)?;
    let stored = Stored::parse(&text).ok_or_else(|| damaged("na USB"))?;
    stored.check(mode, pair)?;
    Ok((text, stored))
}

fn public_keys(mode: &Mode, folder: &Path) -> Outcome<PublicKeys> {
    let name = files::public_name(mode);
    let data = files::read(&folder.join(name), 1024)
        .explain(|| format!("Chýba súbor {name}. Jeho kópia je na každom USB s kľúčmi."))?;
    PublicKeys::parse(&data)
}

/// Three attempts at the password, then the keys must belong to the public ones.
fn unlock(mode: &Mode, stored: &Stored, public: &PublicPair) -> Outcome<(TajneKluce, Secret)> {
    for left in (0..3).rev() {
        let password = ask_password(mode, "Heslo kľúčov (nezobrazuje sa): ")?;
        if let Some(keys) = stored.open(&password) {
            if PublicPair::of(&keys) != *public {
                return refuse(
                    "Tajné kľúče nepatria k súboru release-keys.txt. Nič som neurobil, napíš to vláknu IRIS.",
                );
            }
            return Ok((keys, password));
        }
        if left > 0 {
            println!("  Heslo nesedí. Znova.");
        }
    }
    refuse("Heslo nesedí (tri pokusy). Nič som nezmenil. Pozri papier s heslom a začni znova.")
}

/// A stored pair just read back from its disk: it opens, its trial signature holds, and not for a release.
fn prove(mode: &Mode, text: &[u8], pair: Pair, password: &Secret, public: &PublicPair) -> Outcome<()> {
    let failed = || {
        Problem(format!(
            "Skúška uloženého kľúča ({}) zlyhala. Vymeň USB alebo disk a začni znova.",
            pair.name()
        ))
    };
    let stored = Stored::parse(text).ok_or_else(failed)?;
    stored.check(mode, pair)?;
    let keys = stored
        .open(password)
        .filter(|keys| PublicPair::of(keys) == *public)
        .ok_or_else(failed)?;
    let message = format!("skuska {}", hex(&random::<16>()?)).into_bytes();
    let signature = keys
        .podpis(TRIAL_CONTEXT, &message, &random()?)
        .ok_or_else(failed)?
        .into_bytes();
    if !public.verify(TRIAL_CONTEXT, &message, &signature) || public.verify(CONTEXT, &message, &signature) {
        return Err(failed());
    }
    println!("    {}: uložený, otvorený heslom, skúšobný podpis sedí", pair.name());
    Ok(())
}

fn read_back(path: &Path) -> Outcome<Vec<u8>> {
    files::read_from_disk(path).explain(|| {
        format!(
            "Súbor {} sa po zápise nedá prečítať. Vymeň USB alebo disk.",
            files::name(path)
        )
    })
}

fn must_be_new(folder: &Path, place: &str) -> Outcome<()> {
    let found = files::key_files(folder)?;
    if found.is_empty() {
        return Ok(());
    }
    refuse(format!(
        "{place} už je: {}. Existujúce kľúče nikdy neprepíšem. Ak ostali po prerušenom pokuse a release-keys.txt si \
         ešte nikomu neposlal, presuň ich do iného priečinka a začni znova.",
        found.join(", ")
    ))
}

// ---- vytvorit ----------------------------------------------------------------------------------------------------------

pub fn create(mode: &Mode, folder: &Path) -> Outcome<()> {
    let folder = files::keys_folder(mode, folder)?;
    must_be_new(&folder, "V priečinku KLUCE-IRIS")?;
    println!("\nVytvorím dva páry kľúčov:");
    println!("  hlavný pár   – v tomto priečinku, chráni ho Windows aj heslo");
    println!("  záložný pár  – len na USB kľúči, v počítači nebude nikdy");
    let stick = files::stick(mode, &folder, "USB kľúč pre ZÁLOŽNÝ pár")?;
    must_be_new(&stick, "Na USB")?;
    let password = choose_password(mode)?;

    println!("\nVytváram kľúče (pár sekúnd)…");
    let (main, backup) = (new_keys()?, new_keys()?);
    let public = PublicKeys {
        main: PublicPair::of(&main),
        backup: PublicPair::of(&backup),
    };
    let public_text = public.text();
    // refuses also two equal pairs, which only a broken generator could give
    PublicKeys::parse(public_text.as_bytes())?;
    let record = Record::only(Version::NONE).text();
    Run::guard(|run| {
        let (on_stick, on_disk) = (stick.join(BACKUP), folder.join(MAIN));
        run.write(
            &on_stick,
            lock(&backup, Pair::Backup, mode.trial(), &password)?.as_bytes(),
        )?;
        run.write(
            &on_disk,
            wrap(&lock(&main, Pair::Main, mode.trial(), &password)?)?.as_bytes(),
        )?;
        drop((main, backup));
        println!("Skúšam, čo sa uložilo:");
        prove(
            mode,
            &unwrap(&read_back(&on_disk)?)?,
            Pair::Main,
            &password,
            &public.main,
        )?;
        prove(mode, &read_back(&on_stick)?, Pair::Backup, &password, &public.backup)?;
        for place in [&stick, &folder] {
            run.write(&place.join(RECORD), record.as_bytes())?;
            run.write(&place.join(files::public_name(mode)), public_text.as_bytes())?;
        }
        Ok(())
    })?;
    println!("\n{LINE}");
    println!("Kľúče sú hotové. Odpíš si na papier ODTLAČOK verejných kľúčov:\n");
    println!("    {}\n", fingerprint(public_text.as_bytes()));
    println!("Do IRIS patrí len súbor {}. Nie je tajný.", files::public_name(mode));
    println!("USB so záložným párom vytiahni a ulož ho inde ako počítač a papier s heslom.");
    println!("Teraz vezmi INÝ USB kľúč a spusti KLUCE-ZALOHA.bat.");
    println!("{LINE}");
    Ok(())
}

// ---- zaloha ------------------------------------------------------------------------------------------------------------

pub fn back_up(mode: &Mode, folder: &Path) -> Outcome<()> {
    let folder = files::keys_folder(mode, folder)?;
    let (text, stored) = main_pair(mode, &folder)?;
    let public = public_keys(mode, &folder)?;
    let stick = files::stick(
        mode,
        &folder,
        "USB kľúč pre zálohu HLAVNÉHO páru – iný, než je záložný pár",
    )?;
    if files::key_files(&stick)?
        .iter()
        .any(|name| name.to_lowercase().starts_with("iris-zalozny-kluc"))
    {
        return refuse("Na tomto USB je záložný pár. Oba páry nesmú byť spolu – vezmi iný USB kľúč.");
    }
    must_be_new(&stick, "Na USB")?;
    let (_, password) = unlock(mode, &stored, &public.main)?;
    Run::guard(|run| {
        let copy = stick.join(MAIN_COPY);
        run.write(&copy, &text)?;
        println!("Skúšam, čo sa uložilo:");
        prove(mode, &read_back(&copy)?, Pair::Main, &password, &public.main)?;
        run.write(&stick.join(files::public_name(mode)), public.text().as_bytes())?;
        // a damaged record must not stop a backup; the restoration asks for the version then
        Record::read(&folder).map_or(Ok(()), |record| {
            run.write(&stick.join(RECORD), record.text().as_bytes())
        })
    })?;
    println!("\nZáloha hlavného páru je na USB. Otvorí ju len heslo z papiera.");
    println!("USB vytiahni a ulož ho inde ako počítač, papier s heslom aj USB so záložným párom.");
    Ok(())
}

// ---- obnova ------------------------------------------------------------------------------------------------------------

/// The record for a new computer: what the backup remembers, or a later version that the owner knows of.
fn restored_record(stick: &Path) -> Outcome<Record> {
    let old = Record::read(stick);
    match &old {
        Some(record) => println!("\nZáloha si pamätá naposledy podpísanú verziu {}.", record.version),
        None => println!("\nZáloha nemá záznam o naposledy podpísanej verzii."),
    }
    println!("Pozri na GitHube (Releases), ktorú verziu siete IRIS si hlavným párom podpísal ako poslednú.");
    loop {
        let typed = ask(if old.is_some() {
            "Ak je novšia, napíš jej číslo, inak len Enter: "
        } else {
            "Napíš jej číslo (0.0.0 = zatiaľ žiadna): "
        })?;
        match (Version::parse(&typed), &old) {
            (Some(version), Some(record)) if version < record.version => {
                println!("  Záloha pozná novšiu verziu. Znova.")
            }
            (Some(version), Some(record)) if version == record.version => break,
            (Some(version), _) => return Ok(Record::only(version)),
            (None, Some(_)) if typed.is_empty() => break,
            _ => println!("  Číslo má tvar 0.7.0. Znova."),
        }
    }
    Ok(old.unwrap_or(Record::only(Version::NONE)))
}

pub fn restore(mode: &Mode, folder: &Path) -> Outcome<()> {
    let folder = files::keys_folder(mode, folder)?;
    let (main, public_path) = (folder.join(MAIN), folder.join(files::public_name(mode)));
    // what Windows does not open is put aside; what cannot even be read, or opens to other keys, stays untouched
    let present = files::exists(&folder, MAIN);
    let mut opened = None;
    if present {
        let data = files::read(&main, pair::LARGEST)
            .explain(|| format!("Súbor {MAIN} sa nedá prečítať. Reštartuj počítač a začni znova."))?;
        opened = unwrap(&data).ok().and_then(|text| Stored::parse(&text));
    }
    if let Some(stored) = &opened {
        stored.check(mode, Pair::Main)?;
        if files::exists(&folder, files::public_name(mode)) && Record::read(&folder).is_some() {
            println!(
                "\nHlavný kľúč v tomto priečinku je v poriadku a Windows ho otvorí. Obnova netreba, nič som nezmenil."
            );
            return Ok(());
        }
    }
    let stick = files::stick(mode, &folder, "USB kľúč so zálohou HLAVNÉHO páru")?;
    let (text, stored) = pair_on_stick(mode, &stick.join(MAIN_COPY), Pair::Main)?;
    if opened
        .as_ref()
        .is_some_and(|opened| opened.fingerprint != stored.fingerprint)
    {
        return refuse("V priečinku je iný hlavný kľúč ako v zálohe. Neprepíšem ho, napíš to vláknu IRIS.");
    }
    let public = public_keys(mode, &stick)?;
    let has_public = files::exists(&folder, files::public_name(mode));
    if has_public && files::read(&public_path, 1024).ok() != Some(public.text().into_bytes()) {
        return refuse("V priečinku sú iné verejné kľúče ako na USB. Nič som nezmenil, napíš to vláknu IRIS.");
    }
    let (_, password) = unlock(mode, &stored, &public.main)?;
    let record = if Record::read(&folder).is_some() {
        None
    } else {
        Some(restored_record(&stick)?)
    };
    Run::guard(|run| {
        if opened.is_none() {
            if present {
                println!(
                    "Starý súbor Windows neotvoril. Odložil som ho ako {}.",
                    run.move_aside(&main, "neotvoritelny")?
                );
            }
            let inner = std::str::from_utf8(&text).map_err(|_| damaged("na USB"))?;
            run.write(&main, wrap(inner)?.as_bytes())?;
            println!("Skúšam, čo sa uložilo:");
            prove(mode, &unwrap(&read_back(&main)?)?, Pair::Main, &password, &public.main)?;
        }
        if !has_public {
            run.write(&public_path, public.text().as_bytes())?;
        }
        if let Some(record) = record {
            if files::exists(&folder, RECORD) {
                run.move_aside(&folder.join(RECORD), "poskodeny")?;
            }
            run.write(&folder.join(RECORD), record.text().as_bytes())?;
        }
        Ok(())
    })?;
    println!("\nHlavný pár je obnovený. Odtlačok verejných kľúčov – porovnaj ho s papierom:\n");
    println!("    {}\n", fingerprint(public.text().as_bytes()));
    println!("USB so zálohou vytiahni a odlož.");
    Ok(())
}

// ---- podpisat ----------------------------------------------------------------------------------------------------------

/// What the main pair has signed, when the backup pair is to sign. After the loss of the computer nothing tells it here.
fn main_record(folder: &Path) -> Outcome<Option<Record>> {
    let record = Record::read(folder);
    if record.is_none() && (files::exists(folder, RECORD) || files::exists(folder, MAIN)) {
        return refuse(format!(
            "V priečinku KLUCE-IRIS chýba alebo je poškodený záznam {RECORD}. Nepodpisujem. Doplní ho KLUCE-OBNOVA.bat so \
             zálohou hlavného páru."
        ));
    }
    if record.is_none() {
        println!(
            "V priečinku nie je záznam hlavného páru. Over na GitHube, že táto verzia je vyššia než všetky vydané."
        );
    }
    Ok(record)
}

pub fn sign(mode: &Mode, folder: &Path, backup: bool, manifest: Option<&PathBuf>) -> Outcome<()> {
    let folder = files::keys_folder(mode, folder)?;
    let path = manifest.cloned().unwrap_or_else(|| folder.join(manifest::NAME));
    let file = files::name(&path);
    if path.extension().is_none_or(|extension| extension != "json") {
        return refuse("Manifest musí byť súbor .json.");
    }
    let read = || {
        files::read(&path, manifest::LARGEST).explain(|| {
            format!("Súbor {file} sa nedá prečítať. Stiahni ho z vydania na GitHube do priečinka KLUCE-IRIS.")
        })
    };
    let data = read()?;
    let release = manifest::parse(&data, manifest::now())?;
    let digest = hex(&Sha256::z(&data));

    println!("\n{LINE}");
    println!("Verzia:   {}", release.version);
    println!("Commit:   {}", release.commit);
    println!("Vznikla:  {}", release.created);
    let total = release.files.iter().map(|file| file.size).sum();
    println!("Súborov:  {}, spolu {}", release.files.len(), size_text(total));
    for file in &release.files {
        println!("  {:>10}  {}", size_text(file.size), file.name);
    }
    println!("Súčet manifestu (SHA-256):\n  {digest}");
    println!("{LINE}");

    let pair = if backup { Pair::Backup } else { Pair::Main };
    let (place, stored) = if backup {
        let stick = files::stick(mode, &folder, "USB kľúč so ZÁLOŽNÝM párom")?;
        let stored = pair_on_stick(mode, &stick.join(BACKUP), pair)?.1;
        (stick, stored)
    } else {
        (folder.clone(), main_pair(mode, &folder)?.1)
    };
    let public = public_keys(mode, &place)?;
    // after the loss of the computer only the stick has them; when both do, they must be the same
    if backup && files::exists(&folder, files::public_name(mode)) && public_keys(mode, &folder)? != public {
        return refuse("Verejné kľúče na USB a v priečinku sa líšia. Nepodpisujem, napíš to vláknu IRIS.");
    }
    let Some(last) = Record::read(&place) else {
        let help = if backup {
            "Napíš to vláknu IRIS."
        } else {
            "Doplní ho KLUCE-OBNOVA.bat so zálohou hlavného páru."
        };
        return refuse(format!(
            "Chýba alebo je poškodený záznam {RECORD}. Nepodpisujem. {help}"
        ));
    };
    let again = last
        == Record {
            version: release.version,
            sha256: digest.clone(),
        };
    if release.version <= last.version && !again {
        return refuse(format!(
            "{} už podpísal verziu {}. Verziu {} nepodpíšem – nová musí byť vyššia.",
            if backup { "Záložný pár" } else { "Hlavný pár" },
            last.version,
            release.version
        ));
    }
    // the two pairs sign the same releases: what the main one has signed counts for the backup one, too
    let main_record = if backup { main_record(&folder)? } else { None };
    if let Some(main) = &main_record
        && (release.version < main.version || (release.version == main.version && digest != main.sha256))
    {
        return refuse(format!(
            "Hlavný pár už podpísal verziu {}. Verziu {} záložným párom nepodpíšem – nová musí byť vyššia.",
            main.version, release.version
        ));
    }
    let what = if last.version == Version::NONE {
        "zatiaľ nič".into()
    } else {
        last.version.to_string()
    };
    println!(
        "Naposledy podpísané týmto párom: {what}{}",
        if again { " (presne tento súbor)" } else { "" }
    );
    println!("\nPorovnaj verziu, commit a súčet s tým, čo ukazuje GitHub.");
    if ask("Ak sedia, opíš číslo verzie (inak len Enter): ")? != release.version.to_string() {
        return refuse("Verzia nie je potvrdená. Nič som nepodpísal.");
    }
    let public = public.get(pair);
    let (keys, _) = unlock(mode, &stored, public)?;
    println!("Podpisujem ({})…", pair.name());
    if read()? != data {
        return refuse("Manifest sa medzitým zmenil. Nič som nepodpísal, začni znova.");
    }
    // the record first: once a signature may exist, a lower version is refused; the same file may be signed again
    let record = Record {
        version: release.version,
        sha256: digest,
    };
    record.replace(&place)?;
    if main_record.is_some() {
        record.replace(&folder)?;
    }
    let signature = keys.podpis(CONTEXT, &data, &random()?).map(String::into_bytes);
    drop(keys);
    let Some(signature) = signature.filter(|text| text.len() == TEXT_B && public.verify(CONTEXT, &data, text)) else {
        return refuse("Podpis po vytvorení nesedí. Nič som nezapísal. Spusti podpis znova.");
    };
    let target = path.with_extension("sig");
    Run::guard(|run| {
        if target.symlink_metadata().is_ok() {
            println!(
                "Starší podpis som odložil ako {}.",
                run.move_aside(&target, "predosly")?
            );
        }
        run.write(&target, &signature)?;
        if public.verify(CONTEXT, &data, &read_back(&target)?) {
            Ok(())
        } else {
            refuse("Zapísaný podpis nesedí. Spusti podpis znova.")
        }
    })?;
    println!("\n{LINE}");
    println!(
        "Verzia {} je podpísaná ({}) a podpis je overený.",
        release.version,
        pair.name()
    );
    println!(
        "Na GitHub nahraj súbor {} ({} B).",
        files::name(&target),
        signature.len()
    );
    println!("{LINE}");
    Ok(())
}

// ---- overit, odtlacok --------------------------------------------------------------------------------------------------

fn file_sum(path: &Path) -> io::Result<(u64, String)> {
    let (mut file, mut sum, mut size) = (fs::File::open(path)?, Sha256::novy(), 0);
    let mut part = vec![0; 1 << 20];
    loop {
        match file.read(&mut part)? {
            0 => return Ok((size, hex(&sum.hotovo()))),
            read => {
                sum.pridaj(&part[..read]);
                size += read as u64;
            }
        }
    }
}

pub fn show_fingerprint(path: &Path) -> Outcome<()> {
    let data = files::read(path, 1024).explain(|| format!("Súbor {} sa nedá prečítať.", path.display()))?;
    PublicKeys::parse(&data)?;
    println!(
        "Odtlačok verejných kľúčov: {}\n  Porovnaj ho s papierom.",
        fingerprint(&data)
    );
    Ok(())
}

/// A downloaded release: one whole pair signed its manifest, and the folder holds exactly the files of the manifest –
/// or `some` of them, with their sums to compare on another computer.
pub fn check(folder: &Path, keys: Option<&Path>, some: bool) -> Outcome<()> {
    // never keys out of the checked folder: whoever changed the files could have put them there
    let beside = || {
        std::env::current_exe()
            .ok()
            .map(|program| program.with_file_name("release-keys.txt"))
    };
    let Some(keys) = keys.map(Path::to_path_buf).or_else(beside) else {
        return refuse("Zadaj verejné kľúče: --kluce <súbor>");
    };
    show_fingerprint(&keys)?;
    let public = PublicKeys::parse(&files::read(&keys, 1024).explain(|| "Verejné kľúče sa nedajú prečítať.".into())?)?;
    let part = |name: &str, largest| {
        files::read(&folder.join(name), largest)
            .explain(|| format!("V priečinku sa nedá prečítať {name}. Stiahni ho z vydania."))
    };
    let (data, signature) = (
        part(manifest::NAME, manifest::LARGEST)?,
        part(manifest::SIGNATURE, TEXT_B)?,
    );
    let Some(pair) = [Pair::Main, Pair::Backup]
        .into_iter()
        .find(|pair| public.get(*pair).verify(CONTEXT, &data, &signature))
    else {
        return refuse("PODPIS NEPLATÍ. Nič z tohto priečinka nepoužívaj.");
    };
    let release = manifest::parse(&data, manifest::now())?;
    println!(
        "Podpis platí ({}): verzia {}, commit {}, {}",
        pair.name(),
        release.version,
        &release.commit[..12],
        release.created
    );
    let (mut missing, mut changed) = (0, 0);
    for file in &release.files {
        let path = folder.join(&file.name);
        if !path.is_file() {
            missing += 1;
            if !some {
                println!("  chýba      {}", file.name);
            }
        } else if file_sum(&path).is_ok_and(|found| found == (file.size, file.sha256.clone())) {
            println!("  v poriadku {}", file.name);
            if some {
                println!("             SHA-256 {}", file.sha256);
            }
        } else {
            changed += 1;
            println!("  ZMENENÝ    {}", file.name);
        }
    }
    let unreadable = || "Obsah priečinka sa nedá prečítať.".to_string();
    let mut extra = BTreeSet::new();
    for entry in fs::read_dir(folder).explain(unreadable)? {
        let name = entry.explain(unreadable)?.file_name().to_string_lossy().into_owned();
        if name != manifest::NAME && name != manifest::SIGNATURE && !release.files.iter().any(|file| file.name == name)
        {
            extra.insert(name);
        }
    }
    for name in &extra {
        println!("  NEPODPÍSANÝ {name}");
    }
    let present = release.files.len() - missing;
    if changed + extra.len() > 0 || (missing > 0 && !some) || present == 0 {
        return refuse(format!(
            "Nesedí: zmenené {changed}, chýbajúce {missing}, nepodpísané {}. Nič z priečinka nepoužívaj.",
            extra.len()
        ));
    }
    println!("VŠETKO SEDÍ: súborov {present}.");
    if missing > 0 {
        println!("Ostatných {missing} súborov vydania v priečinku nie je.");
    }
    Ok(())
}

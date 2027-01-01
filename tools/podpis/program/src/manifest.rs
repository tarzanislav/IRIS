//! The manifest of a release: a strict reader and the same rules as `parse_manifest` in podpis.py.

use crate::{Outcome, refuse};
use std::time::{SystemTime, UNIX_EPOCH};

pub const NAME: &str = "iris-network-manifest.json";
pub const SIGNATURE: &str = "iris-network-manifest.sig";
pub const LARGEST: usize = 1 << 20;

/// Three numbers of at most six digits, without leading zeros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version([u32; 3]);

impl Version {
    pub const NONE: Version = Version([0; 3]);

    pub fn parse(text: &str) -> Option<Version> {
        let part = |text: Option<&str>| {
            let text = text?;
            let plain = (1..=6).contains(&text.len()) && text.bytes().all(|c| c.is_ascii_digit());
            (plain && (text == "0" || !text.starts_with('0'))).then(|| text.parse().ok())?
        };
        let mut parts = text.split('.');
        let version = Version([part(parts.next())?, part(parts.next())?, part(parts.next())?]);
        parts.next().is_none().then_some(version)
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [major, minor, patch] = self.0;
        write!(f, "{major}.{minor}.{patch}")
    }
}

#[derive(Debug)]
pub struct File {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug)]
pub struct Manifest {
    pub version: Version,
    pub commit: String,
    pub created: String,
    pub files: Vec<File>,
}

// ---- JSON: objects, lists, plain texts and whole numbers; nothing else occurs in a manifest -------------------------

enum Value {
    Text(String),
    Number(u64),
    List(Vec<Value>),
    Object(Vec<(String, Value)>),
}

struct Reader<'a> {
    rest: &'a [u8],
}

impl Reader<'_> {
    /// The next character after spaces.
    fn next(&mut self) -> Option<u8> {
        while let [b' ' | b'\t' | b'\n' | b'\r', rest @ ..] = self.rest {
            self.rest = rest;
        }
        self.rest.first().copied()
    }

    fn take(&mut self, character: u8) -> Option<()> {
        (self.next()? == character).then(|| self.rest = &self.rest[1..])
    }

    /// Printable ASCII without an escape: no allowed value needs one, and so every text has one spelling.
    fn text(&mut self) -> Option<String> {
        self.take(b'"')?;
        let end = self.rest.iter().position(|&c| c == b'"')?;
        let (text, rest) = self.rest.split_at(end);
        self.rest = &rest[1..];
        let plain = text.iter().all(|&c| (b' '..=b'~').contains(&c) && c != b'\\');
        plain.then(|| text.iter().map(|&c| char::from(c)).collect())
    }

    fn number(&mut self) -> Option<u64> {
        let end = self
            .rest
            .iter()
            .position(|c| !c.is_ascii_digit())
            .unwrap_or(self.rest.len());
        let (digits, rest) = self.rest.split_at(end);
        // what follows must end the value, so that 2.0 and 2e0 are not taken for 2
        let ends = matches!(
            rest.first(),
            None | Some(b' ' | b'\t' | b'\n' | b'\r' | b',' | b'}' | b']')
        );
        self.rest = rest;
        (ends && (digits == b"0" || digits.first() != Some(&b'0')))
            .then(|| std::str::from_utf8(digits).ok()?.parse().ok())?
    }

    /// Items of a list or an object up to its closing character.
    fn items<T>(&mut self, open: u8, close: u8, item: impl Fn(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        self.take(open)?;
        let mut items = Vec::new();
        if self.take(close).is_some() {
            return Some(items);
        }
        loop {
            items.push(item(self)?);
            if self.take(close).is_some() {
                return Some(items);
            }
            self.take(b',')?;
        }
    }

    /// A manifest is three levels deep.
    fn value(&mut self, depth: u8) -> Option<Value> {
        let below = depth.checked_sub(1)?;
        match self.next()? {
            b'"' => self.text().map(Value::Text),
            b'0'..=b'9' => self.number().map(Value::Number),
            b'[' => self.items(b'[', b']', |reader| reader.value(below)).map(Value::List),
            b'{' => {
                let items = self.items(b'{', b'}', |reader| {
                    let name = reader.text()?;
                    reader.take(b':')?;
                    Some((name, reader.value(below)?))
                })?;
                let repeated = |i: usize| items[..i].iter().any(|(name, _)| *name == items[i].0);
                (items.len() <= 16 && !(0..items.len()).any(repeated)).then_some(Value::Object(items))
            }
            _ => None,
        }
    }
}

fn read(data: &[u8]) -> Option<Value> {
    let mut reader = Reader { rest: data };
    let value = reader.value(4)?;
    reader.next().is_none().then_some(value)
}

/// The values of exactly these names, whatever their order.
fn fields<const N: usize>(value: Value, names: [&str; N]) -> Option<[Value; N]> {
    let Value::Object(mut items) = value else { return None };
    if items.len() != N {
        return None;
    }
    let mut found = Vec::with_capacity(N);
    for name in names {
        let place = items.iter().position(|(other, _)| other == name)?;
        found.push(items.swap_remove(place).1);
    }
    found.try_into().ok()
}

// ---- time ------------------------------------------------------------------------------------------------------------

/// Days from 1970-01-01 to a day of the Gregorian calendar: years counted from March, so that the leap day is the last.
fn days(year: i64, month: i64, day: i64) -> i64 {
    let (year, month) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    year * 365 + year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400) + (153 * month + 2) / 5 + day
        - 719_469
}

/// Seconds since 1970 of `2027-01-01T10:00:00Z`; `None` for another form or a time that does not exist.
fn seconds(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let form = bytes.len() == 20
        && bytes
            .iter()
            .zip(b"dddd-dd-ddTdd:dd:ddZ")
            .all(|(c, f)| if *f == b'd' { c.is_ascii_digit() } else { c == f });
    if !form {
        return None;
    }
    let number = |from: usize, to: usize| text[from..to].parse::<i64>().ok();
    let (year, month, day) = (number(0, 4)?, number(5, 7)?, number(8, 10)?);
    let (hour, minute, second) = (number(11, 13)?, number(14, 16)?, number(17, 19)?);
    if year < 1 || !(1..=12).contains(&month) || day < 1 || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let (year_after, month_after) = if month == 12 { (year + 1, 1) } else { (year, month + 1) };
    let day = days(year, month, 1) + day - 1;
    (day < days(year_after, month_after, 1)).then_some(((day * 24 + hour) * 60 + minute) * 60 + second)
}

/// What the clock of this computer shows, for the message about a wrong one.
fn clock(now: i64) -> String {
    let (day, second) = (now.div_euclid(86_400), now.rem_euclid(86_400));
    let year = (1970..).find(|year| days(year + 1, 1, 1) > day).unwrap_or(1970);
    let month = (1..=12).rev().find(|month| days(year, *month, 1) <= day).unwrap_or(1);
    let day = day - days(year, month, 1) + 1;
    format!(
        "{day}. {month}. {year} {:02}:{:02} UTC",
        second / 3600,
        second / 60 % 60
    )
}

pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |passed| passed.as_secs() as i64)
}

// ---- the rules -------------------------------------------------------------------------------------------------------

fn is_hex(text: &str, size: usize) -> bool {
    text.len() == size && text.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_name(text: &str) -> bool {
    text.len() <= 128
        && text.starts_with(|c: char| c.is_ascii_alphanumeric())
        && text.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn judge(data: &[u8], now: i64) -> Result<Manifest, String> {
    use Value::{List, Number, Text};
    if data.len() > LARGEST {
        return Err("je priveľký".into());
    }
    let value = read(data).ok_or("nie je to správny JSON s jednoduchými hodnotami")?;
    let values = fields(value, ["format", "product", "version", "commit", "created", "files"]);
    let [format, product, version, commit, created, files] = values.ok_or("nemá presne očakávané položky")?;
    match (format, product) {
        (Number(2), Text(product)) if product == "iris-network" => {}
        _ => return Err("je to iný formát alebo iný program".into()),
    }
    let (Text(version), Text(commit), Text(created), List(list)) = (version, commit, created, files) else {
        return Err("položky majú iný typ".into());
    };
    let version = Version::parse(&version).ok_or("číslo verzie nemá tvar X.Y.Z")?;
    if !is_hex(&commit, 40) {
        return Err("commit nemá 40 číslic".into());
    }
    let time = seconds(&created).ok_or("čas nemá správny tvar alebo neexistuje")?;
    if time > now + 600 {
        let clock = clock(now);
        return Err(format!(
            "vznikol v budúcnosti ({created}), alebo má počítač zlý čas (ukazuje {clock}) – oprav ho"
        ));
    }
    if list.is_empty() || list.len() > 1000 {
        return Err("nemá zoznam súborov".into());
    }
    let mut files: Vec<File> = Vec::with_capacity(list.len());
    for file in list {
        let values = fields(file, ["name", "size", "sha256"]).ok_or("súbor nemá presne meno, veľkosť a súčet")?;
        let [Text(name), Number(size), Text(sha256)] = values else {
            return Err("súbor má položky iného typu".into());
        };
        if !is_name(&name) {
            return Err("meno súboru má nedovolené znaky".into());
        }
        if size >= 1 << 40 {
            return Err(format!("zlá veľkosť súboru {name}"));
        }
        if !is_hex(&sha256, 64) {
            return Err(format!("zlý súčet súboru {name}"));
        }
        if name == NAME || name == SIGNATURE {
            return Err("obsahuje sám seba".into());
        }
        // Windows does not tell a.txt from A.txt
        if files.last().is_some_and(|last| last.name >= name)
            || files.iter().any(|other| other.name.eq_ignore_ascii_case(&name))
        {
            return Err("súbory nie sú zoradené alebo sa opakujú".into());
        }
        files.push(File { name, size, sha256 });
    }
    Ok(Manifest {
        version,
        commit,
        created,
        files,
    })
}

pub fn parse(data: &[u8], now: i64) -> Outcome<Manifest> {
    judge(data, now).or_else(|why| refuse(format!("Manifest sa nedá prijať: {why}.")))
}

pub fn size_text(size: u64) -> String {
    if size < 1000 {
        return format!("{size} B");
    }
    let (mut value, mut unit) = (size as f64 / 1e3, "kB");
    for larger in ["MB", "GB"] {
        if value >= 1000.0 {
            (value, unit) = (value / 1000.0, larger);
        }
    }
    format!("{value:.1} {unit}").replace('.', ",")
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = include_str!("../../vzory/iris/manifest.json");
    /// 2027-01-02 00:00 UTC
    const NOW: i64 = 1_798_848_000;

    fn taken(text: &str) -> bool {
        parse(text.as_bytes(), NOW).is_ok()
    }

    #[test]
    fn a_good_one() {
        let manifest = parse(GOOD.as_bytes(), NOW).unwrap();
        assert_eq!(
            (manifest.version.to_string().as_str(), manifest.files.len()),
            ("0.7.0", 2)
        );
        assert_eq!(
            (manifest.files[1].name.as_str(), manifest.files[1].size),
            ("b-2.bin", 1000)
        );
        // the order of the items and the spaces do not matter
        assert!(taken(&GOOD.split_whitespace().collect::<String>()));
        assert!(taken(&GOOD.replace("\"format\": 2,", "").replacen(
            "\"commit\"",
            "\"format\": 2, \"commit\"",
            1
        )));
    }

    #[test]
    fn bad_values() {
        for (from, to) in [
            ("{", "\u{feff}{"),
            ("\"format\": 2", "\"format\": 1"),
            ("\"format\": 2", "\"format\": 2.0"),
            ("\"format\": 2", "\"format\": 2e0"),
            ("\"format\": 2", "\"format\": 02"),
            ("\"format\": 2", "\"format\": -2"),
            ("\"format\": 2", "\"format\": true"),
            ("\"format\": 2", "\"format\": \"2\""),
            ("\"format\": 2", "\"format\": 2, \"format\": 2"),
            ("\"format\": 2", "\"format\": 2, \"extra\": 1"),
            ("\"format\": 2,", ""),
            ("\"format\": 2", "\"format\": 99999999999999999999999"),
            ("iris-network", "iris"),
            ("iris-network", "iris-\\u006eetwork"),
            ("iris-network", "íris-network"),
            ("\"0.7.0\"", "\"0.7\""),
            ("\"0.7.0\"", "\"0.07.0\""),
            ("\"0.7.0\"", "\"0.7.0.1\""),
            ("\"0.7.0\"", "\"0.7.0\n\""),
            ("\"0.7.0\"", "\"0.7.+1\""),
            ("\"0.7.0\"", "\"0.7.1234567\""),
            ("\"0.7.0\"", "7"),
            ("0123456789abcdef", "0123456789ABCDEF"),
            ("0123456789abcdef", ""),
            ("2027-01-01T10:00:00Z", "2027-01-02T00:10:01Z"),
            ("2027-01-01T10:00:00Z", "2026-02-29T00:00:00Z"),
            ("2027-01-01T10:00:00Z", "2026-13-01T00:00:00Z"),
            ("2027-01-01T10:00:00Z", "2026-12-00T00:00:00Z"),
            ("2027-01-01T10:00:00Z", "2026-12-01T24:00:00Z"),
            ("2027-01-01T10:00:00Z", "2026-12-01T00:00:60Z"),
            ("2027-01-01T10:00:00Z", "0000-12-01T00:00:00Z"),
            ("2027-01-01T10:00:00Z", "2026-12-01T00:00:00+01:00"),
            ("a.txt", "../a"),
            ("a.txt", "a/b"),
            ("a.txt", ".a"),
            ("a.txt", ""),
            ("a.txt", "c.txt"),
            ("a.txt", "b-2.bin"),
            ("a.txt", "B-2.bin"),
            ("a.txt", "iris-network-manifest.sig"),
            ("\"size\": 1000", "\"size\": -1"),
            ("\"size\": 1000", "\"size\": \"1\""),
            ("\"size\": 1000", "\"size\": 1099511627776"),
            ("\"size\": 1000", "\"size\": 1000, \"x\": 1"),
            ("\"sha256\"", "\"sha512\""),
        ] {
            let text = GOOD.replacen(from, to, 1);
            assert!(text != GOOD && !taken(&text), "{from} -> {to}");
        }
        for text in ["", "{", "[]", "{}", "2", "\"", "[[[[[[1]]]]]]", "nic"] {
            assert!(!taken(text), "{text}");
        }
        assert!(!taken(&format!("{GOOD}x")) && !taken(&format!("{GOOD}{GOOD}")));
        assert!(!taken(&format!("{}[]}}", &GOOD[..GOOD.find('[').unwrap()])), "no files");
        assert!(!taken(&format!("{GOOD}{}", " ".repeat(LARGEST))));
    }

    #[test]
    fn time_and_sizes() {
        for (text, expected) in [
            ("1970-01-01T00:00:00Z", 0),
            ("2000-02-29T12:00:01Z", 951_825_601),
            ("2024-12-31T23:59:59Z", 1_735_689_599),
            ("2027-01-02T00:00:00Z", NOW),
        ] {
            assert_eq!(seconds(text), Some(expected), "{text}");
        }
        assert_eq!(clock(951_825_601), "29. 2. 2000 12:00 UTC");
        assert_eq!(clock(1_735_689_599), "31. 12. 2024 23:59 UTC");
        assert!(
            taken(&GOOD.replace("2027-01-01T10:00:00Z", "2027-01-02T00:10:00Z")),
            "ten minutes are allowed"
        );
        assert_eq!(
            [
                size_text(999),
                size_text(1000),
                size_text(25_500_000),
                size_text(3 << 40)
            ],
            ["999 B", "1,0 kB", "25,5 MB", "3298,5 GB"]
        );
    }

    #[test]
    fn versions_compare_as_numbers() {
        let version = |text| Version::parse(text).unwrap();
        assert!(
            version("0.10.0") > version("0.9.9")
                && version("1.0.0") > version("0.999999.0")
                && version("0.0.0") == Version::NONE
        );
    }
}

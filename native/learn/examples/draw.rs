//! Draws lines and tells how fast, or writes a short record of each line to compare with the C# learning
//! (`tools/native/draw`): `draw <time|dump|fonts> [--fonts folder;folder] [--lines n] [--seed n] [--threads n]`.

use std::fmt::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use iris_core::kernels::KernelPath;
use iris_core::team;
use iris_learn::draw::random::Random;
use iris_learn::draw::texts::{LineTexts, Reader, Sentences};
use iris_learn::draw::{find_fonts, Desk, LineArtist, LONGEST, WIDEST};

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        arguments
            .iter()
            .position(|a| a == name)
            .and_then(|i| arguments.get(i + 1))
    };
    let number = |name: &str, default: usize| option(name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let folders = option("--fonts").map_or("/usr/share/fonts", |v| v);
    let folders: Vec<PathBuf> = folders.split(';').map(PathBuf::from).collect();
    let (count, seed, threads) = (number("--lines", 1000), number("--seed", 1), number("--threads", 1));
    let reader = Reader::default();
    let excluded = ["Math", "Display", "Unifont", "Symbol"];
    let fonts = team::with_team(threads, || find_fonts(&folders, &reader, &excluded));
    let path = KernelPath::preferred();
    let artist = LineArtist::new(fonts, reader, path).expect("a font with all the characters");
    let sentences = Sentences::default();
    let texts = || LineTexts::new(artist.reader(), &sentences, seed as i32 * 131);
    let random = || Random::new(seed as i32 * 7919);
    match arguments.first().map(String::as_str) {
        Some("fonts") => artist
            .fonts()
            .for_each(|f| println!("{}\t{}", f.name(), f.file().display())),
        Some("dump") => {
            let (mut texts, mut random, mut desk) = (texts(), random(), Desk::default());
            let mut record = String::new();
            for i in 0..count {
                let text = texts.next_line(LONGEST);
                let line = artist.line(&text, &mut random, WIDEST, &mut desk);
                let text: String = text.iter().collect();
                let _ = match line {
                    // FNV-1a of the bits of the ink
                    Some(line) => {
                        let sum = line.ink.iter().fold(0xCBF2_9CE4_8422_2325u64, |sum, v| {
                            (sum ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01B3)
                        });
                        writeln!(record, "{i}\t{}\t{sum:016x}\t{text}", line.width)
                    }
                    None => writeln!(record, "{i}\t-\t-\t{text}"),
                };
            }
            print!("{record}");
        }
        _ => {
            // the best of a few rounds: other programs only ever make it slower
            let mut best = Duration::MAX;
            let mut lines = 0;
            for _ in 0..number("--rounds", 5) {
                let start = Instant::now();
                lines = if threads == 1 {
                    let (mut texts, mut random, mut desk) = (texts(), random(), Desk::default());
                    let line = |_| artist.line(&texts.next_line(LONGEST), &mut random, WIDEST, &mut desk);
                    (0..count).filter_map(line).count()
                } else {
                    team::with_team(threads, || artist.lines(&sentences, seed as u64, 0, count).len())
                };
                best = best.min(start.elapsed());
            }
            println!(
                "{:.4} ms\t{lines} of {count} lines\t{threads} threads\t{} fonts\t{}",
                best.as_secs_f64() * 1000.0 / count as f64,
                artist.fonts().len(),
                path.name()
            );
        }
    }
}

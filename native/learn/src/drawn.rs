//! Lines drawn ahead, as the drawing thread of `LabLearner.cs`: while the network learns from one batch, a thread of its
//! own draws the lines of the next ones, so the drawing disappears from the time of a step (the way the old consoles
//! computed the next row of the picture while the beam drew this one).
//!
//! The lines of a seed are numbered, and each depends only on the seed and its number, so they come out in the order of
//! their numbers whoever draws them and however far ahead: a step learns the same lines to the bit with the drawing ahead,
//! without it ([`Drawer::inline`]), and with any number of threads that draw.
//!
//! The drawing thread waits asleep while enough lines are ready – it never spins – and draws again as soon as the
//! trainer takes some. On a computer whose every core works for the team it takes a core from the team only for the
//! moments it draws, as long as the same drawing would take between the steps.

use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use iris_core::team;

use crate::draw::texts::Sentences;
use crate::draw::LineArtist;
use crate::network::Line;
use crate::shape::OcrShape;

/// What the lines are drawn from: the artist, the sentences, the reader they are for and the seed of the sequence.
#[derive(Clone)]
pub struct Drawing {
    pub artist: Arc<LineArtist>,
    pub sentences: Arc<Sentences>,
    pub shape: OcrShape,
    pub seed: u64,
}

impl Drawing {
    /// The lines `first ..` as lines of the reader, `count` of them (drawn by the team of this thread, when it has one);
    /// a line with a character the reader does not know is left out.
    pub fn lines(&self, first: u64, count: usize) -> impl Iterator<Item = Line> + '_ {
        let drawn = self.artist.lines(&self.sentences, self.seed, first, count);
        drawn
            .into_iter()
            .filter_map(|line| Line::new(&self.shape, line.ink, line.width, &line.text))
    }
}

/// Lines drawn at once in one go of the drawing thread: few enough to be ready long before a step ends, enough for the
/// threads that draw to share.
const PORTION: usize = 8;

/// Hands out the lines of a [`Drawing`] one after another, from a given number on.
pub struct Drawer {
    way: Way,
}

enum Way {
    /// drawn when asked for, on the thread that asks
    Inline { drawing: Drawing, next: u64 },
    /// drawn ahead by a thread of its own
    Ahead {
        lines: Option<Receiver<Line>>,
        thread: Option<JoinHandle<()>>,
    },
}

impl Drawer {
    /// Draws each line only when it is asked for.
    pub fn inline(drawing: Drawing, first: u64) -> Self {
        Self {
            way: Way::Inline { drawing, next: first },
        }
    }

    /// Draws up to `ahead` lines before they are asked for (two batches is enough: one being learned, one waiting), on a
    /// thread of its own with a team of `threads` (1 = that thread alone).
    pub fn ahead(drawing: Drawing, first: u64, ahead: usize, threads: usize) -> Self {
        // the lines a portion draws wait in the hands of the thread, so the queue itself may be shorter
        let (give, lines) = sync_channel(ahead.saturating_sub(PORTION).max(1));
        let draw = move || {
            team::with_team(threads, || {
                let mut first = first;
                loop {
                    for line in drawing.lines(first, PORTION) {
                        // the trainer has gone
                        if give.send(line).is_err() {
                            return;
                        }
                    }
                    first += PORTION as u64;
                }
            })
        };
        let thread = thread::Builder::new()
            .name("iris drawing".into())
            .spawn(draw)
            .expect("a thread to draw the lines");
        Self {
            way: Way::Ahead {
                lines: Some(lines),
                thread: Some(thread),
            },
        }
    }

    /// The next line.
    pub fn line(&mut self) -> Line {
        match &mut self.way {
            Way::Inline { drawing, next } => loop {
                let line = drawing.lines(*next, 1).next();
                *next += 1;
                if let Some(line) = line {
                    return line;
                }
            },
            Way::Ahead { lines, .. } => {
                let lines = lines.as_ref().expect("the lines are there until the drawer ends");
                lines.recv().expect("the thread that draws the lines failed")
            }
        }
    }
}

impl Drop for Drawer {
    fn drop(&mut self) {
        if let Way::Ahead { lines, thread } = &mut self.way {
            // the thread finds the queue closed after the line it draws now
            drop(lines.take());
            if let Some(thread) = thread.take() {
                let _ = thread.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use iris_core::kernels::KernelPath;

    use super::*;
    use crate::draw::font::FontFace;
    use crate::draw::texts::Reader;

    fn drawing() -> Drawing {
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata");
        let faces = ["invented.ttf", "invented.otf"].iter();
        let faces = faces
            .flat_map(|name| FontFace::load(&testdata.join(name)).unwrap())
            .collect();
        let artist = LineArtist::new(faces, Reader::default(), KernelPath::preferred()).unwrap();
        Drawing {
            artist: Arc::new(artist),
            sentences: Arc::new(Sentences::default()),
            shape: OcrShape::default(),
            seed: 5,
        }
    }

    #[test]
    fn ahead_or_not_the_same_lines() {
        let drawing = drawing();
        let take = |mut drawer: Drawer| (0..21).map(|_| drawer.line()).collect::<Vec<_>>();
        let inline = take(Drawer::inline(drawing.clone(), 3));
        assert_eq!(inline, take(Drawer::ahead(drawing.clone(), 3, 4, 1)));
        assert_eq!(inline, take(Drawer::ahead(drawing.clone(), 3, 64, 3)));
        // the drawer ends also with its queue full
        let full = Drawer::ahead(drawing.clone(), 0, 2, 2);
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(full);
    }
}

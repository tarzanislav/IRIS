//! Finds the translation: greedy (always the most probable next token) or beam search – the same as `Search.cs`. Follows
//! the reference (Hugging Face transformers 5) step by step, so that the same model gives the same tokens: beam search
//! keeps 2 × beams candidates per step, finished beams score the sum of log-probabilities / length^penalty (the end of
//! sentence counts) and the search ends when no running beam can improve (`early_stopping`, `length_penalty`,
//! `renormalize`).

use std::cmp::Ordering;
use std::sync::Arc;

use crate::error::Error;

use super::config::{EarlyStopping, SearchSettings};
use super::kernels::{self, KernelPath};
use super::marian::{DecoderSession, EncodedSource, Marian};
use super::team;
use super::Id;

/// The "very large negative number" with which the reference excludes hypotheses.
const EXCLUDE: f32 = -1.0e9;

/// A translation found by the search: generated tokens (with the end of sentence when it was reached) and its score – the
/// sum of log-probabilities / length^penalty (for greedy search as for beam search).
#[derive(Debug, Clone, PartialEq)]
pub struct Hypothesis {
    pub tokens: Vec<Id>,
    pub score: f32,
}

/// A decoder that gives the logits of the next token for several hypotheses (rows) side by side.
pub trait Decoder {
    fn rows(&self) -> usize;
    fn vocab_size(&self) -> usize;
    /// The kernels (log-softmax computes with the same arithmetic as the model).
    fn path(&self) -> KernelPath;
    /// The last token of every row → logits of the next token `[rows, vocabulary]`.
    fn step(&mut self, tokens: &[Id]) -> Result<&mut [f32], Error>;
    /// Row r continues the hypothesis of row `parents[r]`.
    fn reorder(&mut self, parents: &[usize]);
}

impl Decoder for DecoderSession<'_> {
    fn rows(&self) -> usize {
        DecoderSession::rows(self)
    }
    fn vocab_size(&self) -> usize {
        DecoderSession::vocab_size(self)
    }
    fn path(&self) -> KernelPath {
        DecoderSession::path(self)
    }
    fn step(&mut self, tokens: &[Id]) -> Result<&mut [f32], Error> {
        DecoderSession::step(self, tokens)
    }
    fn reorder(&mut self, parents: &[usize]) {
        DecoderSession::reorder(self, parents)
    }
}

/// Most beams for a vocabulary: a beam keeps the best 2 × beams continuations, and more than some dozens only cost memory.
pub fn most_beams(vocabulary: usize) -> usize {
    (vocabulary / 2).min(64)
}

/// Told how many more sentences have ended (also none), some times a second; an error stops the translation.
pub type GoOn<'a> = &'a dyn Fn(usize) -> Result<(), Error>;

/// Searches for the translations of many sentences, `at_once` of them side by side in one session: every row of weights
/// read from memory then serves all their hypotheses. When a sentence has ended, the next one takes its place, so sentences
/// of different lengths do not wait for each other. `sources` gives the encoded sentences one after another; `done` gets
/// each translation as soon as it is known, with the number of its sentence; `go_on` is asked after every token. Each sentence gets the same to the bit as if
/// it were translated alone. `beams` = 1 is greedy.
pub fn search(
    model: &Marian,
    beams: usize,
    at_once: usize,
    sources: &mut dyn FnMut() -> Result<Option<EncodedSource>, Error>,
    done: &mut dyn FnMut(usize, Hypothesis),
    go_on: GoOn,
) -> Result<(), Error> {
    let settings = &model.config().search;
    let mut session = model.session();
    let (path, vocabulary) = (session.path(), session.vocab_size());
    if beams < 1 || beams > most_beams(vocabulary) {
        return Err(Error::Invalid(format!(
            "the number of beams must be 1 to {}",
            most_beams(vocabulary)
        )));
    }
    let mut running: Vec<(usize, State)> = Vec::new();
    let mut started = 0;
    let mut is_last = false;
    loop {
        while !is_last && running.len() < at_once.max(1) {
            match sources()? {
                Some(source) => {
                    // all the beams start the same, so the first step needs one row
                    session.push(&Arc::new(source), 1);
                    running.push((started, State::new(beams, settings)));
                    started += 1;
                }
                None => is_last = true,
            }
        }
        if running.is_empty() {
            return Ok(());
        }
        // each row of the session: its sentence, its beam and the token to continue with
        let rows: Vec<(&State, usize, Id)> = running
            .iter()
            .flat_map(|(_, state)| state.last_tokens().iter().enumerate().map(move |(b, &t)| (state, b, t)))
            .collect();
        let tokens: Vec<Id> = rows.iter().map(|row| row.2).collect();
        let logits = session.step(&tokens)?;
        let found = team::each(
            logits.chunks_exact_mut(vocabulary).zip(rows),
            |_, (logits, (state, beam, _))| state.look(beam, logits, path, settings),
        );
        let mut parents = Vec::with_capacity(running.len() * beams);
        let mut still_running = Vec::with_capacity(running.len());
        let (mut first, mut ended) = (0, 0);
        for (sentence, mut state) in running {
            let count = state.last_tokens().len();
            match state.advance(&found[first..first + count], settings) {
                Step::Ended(best) => {
                    done(sentence, best);
                    ended += 1;
                }
                Step::GoesOn(from) => {
                    parents.extend(from.into_iter().map(|b| first + b));
                    still_running.push((sentence, state));
                }
            }
            first += count;
        }
        running = still_running;
        session.reorder(&parents);
        go_on(ended)?;
    }
}

/// What one row of logits offers: tokens with their values, the greatest first.
type Offers = Vec<(Id, f32)>;

/// Where the search for one sentence stands after a step.
enum Step {
    Ended(Hypothesis),
    /// for each beam the beam it continues
    GoesOn(Vec<usize>),
}

/// The search for the translation of one sentence.
enum State {
    Greedy(Greedy),
    Beams(Beams),
}

impl State {
    fn new(beams: usize, n: &SearchSettings) -> Self {
        if beams == 1 {
            Self::Greedy(Greedy {
                tokens: Vec::new(),
                last: [n.start_id],
                score: 0.0,
            })
        } else {
            Self::Beams(Beams::new(beams, n))
        }
    }

    fn last_tokens(&self) -> &[Id] {
        match self {
            Self::Greedy(state) => &state.last,
            Self::Beams(state) => &state.last_tokens,
        }
    }

    /// Looks at the logits of a beam; rows are looked at side by side, in any order.
    fn look(&self, beam: usize, row: &mut [f32], path: KernelPath, n: &SearchSettings) -> Offers {
        match self {
            Self::Greedy(state) => state.look(row, path, n),
            Self::Beams(state) => state.look(beam, row, path, n),
        }
    }

    fn advance(&mut self, offers: &[Offers], n: &SearchSettings) -> Step {
        match self {
            Self::Greedy(state) => state.advance(&offers[0], n),
            Self::Beams(state) => state.advance(offers, n),
        }
    }
}

/// Greedy: the logits alone decide (as in the reference), the score is the log-probability.
struct Greedy {
    tokens: Vec<Id>,
    last: [Id; 1],
    score: f32,
}

impl Greedy {
    fn look(&self, row: &mut [f32], path: KernelPath, n: &SearchSettings) -> Offers {
        let normalizer = kernels::log_sum_exp(path, row);
        restrict(row, self.tokens.len() + 1, n);
        let next = kernels::argmax(row);
        vec![(next as Id, (f64::from(row[next]) - normalizer) as f32)]
    }

    fn advance(&mut self, offers: &Offers, n: &SearchSettings) -> Step {
        let (next, value) = offers[0];
        self.score += value;
        self.tokens.push(next);
        self.last = [next];
        if next != n.eos_id && self.tokens.len() + 1 < n.max_length {
            return Step::GoesOn(vec![0]);
        }
        let divisor = (self.tokens.len() as f64).powf(f64::from(n.length_penalty)) as f32;
        Step::Ended(Hypothesis {
            tokens: std::mem::take(&mut self.tokens),
            score: self.score / divisor,
        })
    }
}

/// Beam search.
struct Beams {
    running: Vec<Vec<Id>>,
    running_scores: Vec<f32>,
    /// one per row of the session: at the start all the beams are the same, so one row stands for them
    last_tokens: Vec<Id>,
    finished: Vec<Vec<Id>>,
    finished_scores: Vec<f32>,
    is_finished: Vec<bool>,
    improvable: bool,
    length: usize,
}

impl Beams {
    fn new(beams: usize, n: &SearchSettings) -> Self {
        Self {
            running: vec![Vec::new(); beams],
            running_scores: (0..beams).map(|b| if b == 0 { 0.0 } else { EXCLUDE }).collect(),
            last_tokens: vec![n.start_id],
            finished: vec![Vec::new(); beams],
            finished_scores: vec![EXCLUDE; beams],
            is_finished: vec![false; beams],
            improvable: true,
            length: 1,
        }
    }

    /// The best 2 × beams continuations of a beam: log-probabilities plus the score of the beam.
    fn look(&self, beam: usize, row: &mut [f32], path: KernelPath, n: &SearchSettings) -> Offers {
        // with renormalization the reference normalizes again after the restriction – which is one normalization of the
        // restricted logits
        if n.renormalize {
            restrict(row, self.length, n);
            kernels::log_softmax(path, row);
        } else {
            kernels::log_softmax(path, row);
            restrict(row, self.length, n);
        }
        let score = self.running_scores[beam];
        row.iter_mut().for_each(|v| *v += score);
        top(row, 2 * self.running.len())
            .into_iter()
            .map(|t| (t as Id, row[t]))
            .collect()
    }

    fn advance(&mut self, offers: &[Offers], n: &SearchSettings) -> Step {
        let beams = self.running.len();
        let keep = 2 * beams;
        // the best 2 × beams continuations: the best of the best of each beam
        let offers: Vec<(usize, Id, f32)> = offers
            .iter()
            .enumerate()
            .flat_map(|(b, row)| row.iter().map(move |&(t, v)| (b, t, v)))
            .collect();
        let values: Vec<f32> = offers.iter().map(|o| o.2).collect();
        let best: Vec<(usize, Id, f32)> = top(&values, keep).into_iter().map(|c| offers[c]).collect();
        let is_end = |token: Id| token == n.eos_id || self.length + 1 >= n.max_length;
        let ends: Vec<bool> = best.iter().map(|&(_, token, _)| is_end(token)).collect();
        let all_end = ends.iter().all(|&e| e);

        // beams that go on: the best continuations that have not ended
        let open_scores: Vec<f32> = (0..keep)
            .map(|c| best[c].2 + if ends[c] { EXCLUDE } else { 0.0 })
            .collect();
        let next_beams = top(&open_scores, beams);

        // finished hypotheses: the old ones and the continuations among the best `beams` that have ended
        let divisor = (self.length as f64).powf(f64::from(n.length_penalty)) as f32;
        let full = n.early_stopping == EarlyStopping::Always && self.is_finished.iter().all(|&f| f);
        let mut merged = vec![0f32; beams + keep];
        merged[..beams].copy_from_slice(&self.finished_scores);
        for c in 0..keep {
            let mut s = best[c].2 / divisor;
            if full {
                s += EXCLUDE;
            }
            if !self.improvable {
                s += EXCLUDE;
            }
            if !(ends[c] && c < beams) {
                s += EXCLUDE;
            }
            merged[beams + c] = s;
        }
        let best_finished = top(&merged, beams);
        let mut new_finished = Vec::with_capacity(beams);
        let mut new_scores = vec![0f32; beams];
        let mut new_is_finished = vec![false; beams];
        for (j, &m) in best_finished.iter().enumerate() {
            new_scores[j] = merged[m];
            if m < beams {
                new_finished.push(std::mem::take(&mut self.finished[m]));
                new_is_finished[j] = self.is_finished[m];
            } else {
                let c = m - beams;
                let mut h = self.running[best[c].0].clone();
                h.push(best[c].1);
                new_finished.push(h);
                new_is_finished[j] = ends[c] && c < beams;
            }
        }
        self.finished = new_finished;
        self.finished_scores = new_scores;
        self.is_finished = new_is_finished;

        let parents: Vec<usize> = next_beams.iter().map(|&c| best[c].0).collect();
        self.last_tokens = next_beams.iter().map(|&c| best[c].1).collect();
        self.running_scores = next_beams.iter().map(|&c| open_scores[c]).collect();
        let continued = parents.iter().zip(&self.last_tokens);
        self.running = continued
            .map(|(&p, &token)| self.running[p].iter().copied().chain([token]).collect())
            .collect();
        self.length += 1;

        // can a running beam still beat the worst finished one?
        let hope_length = if n.early_stopping == EarlyStopping::Never && n.length_penalty > 0.0 {
            n.max_length - 1
        } else {
            self.length - 1
        };
        let hope = self.running_scores[0] / (hope_length as f64).powf(f64::from(n.length_penalty)) as f32;
        let worst = self.finished_scores.iter().copied().fold(f32::INFINITY, min_net);
        let mut better = false;
        for &f in &self.is_finished {
            better |= hope > if f { worst } else { EXCLUDE };
        }
        self.improvable &= better;
        let still_open = !(self.is_finished.iter().all(|&f| f) && n.early_stopping == EarlyStopping::Always);
        if !(self.improvable && still_open && !all_end) {
            return Step::Ended(Hypothesis {
                tokens: std::mem::take(&mut self.finished[0]),
                score: self.finished_scores[0],
            });
        }
        Step::GoesOn(parents)
    }
}

/// `Enumerable.Min` over float in .NET: NaN wins.
fn min_net(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b < a {
        b
    } else {
        a
    }
}

/// Bad tokens never come; at the last possible place only the end of sentence may come.
fn restrict(row: &mut [f32], length: usize, n: &SearchSettings) {
    for &bad in &n.bad_tokens {
        row[bad as usize] = f32::NEG_INFINITY;
    }
    if !n.forced_eos.is_empty() && length == n.max_length - 1 {
        row.fill(f32::NEG_INFINITY);
        for &end in &n.forced_eos {
            row[end as usize] = 0.0;
        }
    }
}

/// Indexes of the `k` greatest values, the greatest first; equal values keep their order.
pub(crate) fn top(values: &[f32], k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    let mut index = vec![0usize; k];
    let mut value = vec![0f32; k];
    let mut count = 0;
    let mut i = 0;
    while i < values.len() {
        // a vocabulary has few values that get in: eight of them that cannot are passed over at once (a comparison
        // the processor makes for all eight side by side)
        if count == k && i.is_multiple_of(8) && i + 8 <= values.len() {
            let least = value[k - 1];
            if !values[i..i + 8].iter().fold(false, |greater, &v| greater | (v > least)) {
                i += 8;
                continue;
            }
        }
        let v = values[i];
        i += 1;
        // not greater (NaN too) → stays out, as `!(v > value[k - 1])` in C#
        if count == k && v.partial_cmp(&value[k - 1]) != Some(Ordering::Greater) {
            continue;
        }
        let mut p = if count < k {
            count += 1;
            count - 1
        } else {
            k - 1
        };
        while p > 0 && v > value[p - 1] {
            value[p] = value[p - 1];
            index[p] = index[p - 1];
            p -= 1;
        }
        value[p] = v;
        index[p] = i - 1;
    }
    index.truncate(count);
    index
}

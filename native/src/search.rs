//! Finds the translation: greedy (always the most probable next token) or beam search – the same as `Search.cs`. Follows
//! the reference (Hugging Face transformers 5) step by step, so that the same model gives the same tokens: beam search
//! keeps 2 × beams candidates per step, finished beams score the sum of log-probabilities / length^penalty (the end of
//! sentence counts) and the search ends when no running beam can improve (`early_stopping`, `length_penalty`,
//! `renormalize`).

use std::cmp::Ordering;
use std::sync::{Mutex, PoisonError};

use crate::error::Error;

use super::config::{EarlyStopping, SearchSettings};
use super::kernels::{self, KernelPath};
use super::marian::DecoderSession;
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

/// Greedy: the logits alone decide (as in the reference), the score is the log-probability.
pub fn greedy(d: &mut impl Decoder, n: &SearchSettings) -> Result<Hypothesis, Error> {
    if d.rows() != 1 {
        return Err(Error::Invalid("greedy decodes one row".into()));
    }
    let path = d.path();
    let mut tokens = Vec::new();
    let mut last = n.start_id;
    let mut length = 1;
    let mut score = 0f32;
    loop {
        let logits = d.step(&[last])?;
        if let Some(h) = greedy_step(path, logits, n, &mut tokens, &mut score, &mut length) {
            return Ok(h);
        }
        last = *tokens.last().expect("token");
    }
}

/// One greedy step for a row of logits; the finished hypothesis when the end of sentence or the longest output came.
fn greedy_step(
    path: KernelPath,
    logits: &mut [f32],
    n: &SearchSettings,
    tokens: &mut Vec<Id>,
    score: &mut f32,
    length: &mut usize,
) -> Option<Hypothesis> {
    let normalizer = kernels::log_sum_exp(path, logits);
    restrict(logits, *length, n);
    let next = kernels::argmax(logits);
    *score += (f64::from(logits[next]) - normalizer) as f32;
    tokens.push(next as Id);
    *length += 1;
    if next as Id == n.eos_id || *length >= n.max_length {
        let divisor = (tokens.len() as f64).powf(f64::from(n.length_penalty)) as f32;
        return Some(Hypothesis {
            tokens: tokens.clone(),
            score: *score / divisor,
        });
    }
    None
}

/// Greedy for a batch of sentences at once: a row of the session = one sentence with its own source. Finished sentences
/// drop out of the session; each sentence gets the same as if it were translated alone.
pub fn greedy_batch(session: &mut DecoderSession, n: &SearchSettings) -> Result<Vec<Hypothesis>, Error> {
    let count = session.rows();
    let path = session.path();
    let vocabulary = session.vocab_size();
    let mut active: Vec<usize> = (0..count).collect();
    let mut tokens = vec![Vec::new(); count];
    let mut score = vec![0f32; count];
    let mut results: Vec<Option<Hypothesis>> = vec![None; count];
    let mut length = 1;
    while !active.is_empty() {
        let input: Vec<Id> = active
            .iter()
            .map(|&i| tokens[i].last().copied().unwrap_or(n.start_id))
            .collect();
        let logits = session.step(&input)?;
        let (mut retain, mut remaining) = (Vec::new(), Vec::new());
        for (r, &i) in active.iter().enumerate() {
            let mut d = length;
            let row = &mut logits[r * vocabulary..(r + 1) * vocabulary];
            match greedy_step(path, row, n, &mut tokens[i], &mut score[i], &mut d) {
                Some(h) => results[i] = Some(h),
                None => {
                    retain.push(r);
                    remaining.push(i);
                }
            }
        }
        length += 1;
        if retain.len() != active.len() {
            session.retain(&retain);
        }
        active = remaining;
    }
    Ok(results
        .into_iter()
        .map(|h| h.expect("every sentence has ended"))
        .collect())
}

/// Beam search (number of beams = rows of the decoder).
pub fn beam(d: &mut impl Decoder, n: &SearchSettings) -> Result<Hypothesis, Error> {
    let (beams, vocabulary) = (d.rows(), d.vocab_size());
    let path = d.path();
    let keep = 2 * beams;
    if beams as u64 * vocabulary as u64 > i32::MAX as u64 {
        return Err(Error::Invalid("too many beams for this vocabulary".into()));
    }
    let mut running: Vec<Vec<Id>> = vec![Vec::new(); beams];
    let mut running_scores: Vec<f32> = (0..beams).map(|b| if b == 0 { 0.0 } else { EXCLUDE }).collect();
    let mut last_tokens: Vec<Id> = vec![n.start_id; beams];
    let mut finished: Vec<Vec<Id>> = vec![Vec::new(); beams];
    let mut finished_scores = vec![EXCLUDE; beams];
    let mut is_finished = vec![false; beams];
    let mut improvable = true;
    let mut length = 1usize;
    loop {
        // log-probabilities of every continuation of every beam plus the score of the beam, in the place of the logits
        let all = d.step(&last_tokens)?;
        let rows = top_of_rows(all, vocabulary, keep, &|b, row| {
            // with renormalization the reference normalizes again after the restriction – which is one normalization of the
            // restricted logits
            if n.renormalize {
                restrict(row, length, n);
                kernels::log_softmax(path, row);
            } else {
                kernels::log_softmax(path, row);
                restrict(row, length, n);
            }
            let score = running_scores[b];
            row.iter_mut().for_each(|v| *v += score);
        });

        // the best 2 × beams continuations: the best of the best of each beam
        let candidates: Vec<usize> = rows
            .iter()
            .enumerate()
            .flat_map(|(b, row)| row.iter().map(move |&v| b * vocabulary + v))
            .collect();
        let values: Vec<f32> = candidates.iter().map(|&c| all[c]).collect();
        let best: Vec<usize> = top(&values, keep).into_iter().map(|c| candidates[c]).collect();
        let mut parent = vec![0usize; keep];
        let mut token = vec![0 as Id; keep];
        let mut score = vec![0f32; keep];
        let mut ends = vec![false; keep];
        let mut all_end = true;
        for c in 0..keep {
            parent[c] = best[c] / vocabulary;
            token[c] = (best[c] % vocabulary) as Id;
            score[c] = all[best[c]];
            ends[c] = token[c] == n.eos_id || length + 1 >= n.max_length;
            all_end &= ends[c];
        }

        // beams that go on: the best continuations that have not ended
        let open_scores: Vec<f32> = (0..keep)
            .map(|c| score[c] + if ends[c] { EXCLUDE } else { 0.0 })
            .collect();
        let next_beams = top(&open_scores, beams);

        // finished hypotheses: the old ones and the continuations among the best `beams` that have ended
        let divisor = (length as f64).powf(f64::from(n.length_penalty)) as f32;
        let full = n.early_stopping == EarlyStopping::Always && is_finished.iter().all(|&f| f);
        let mut merged = vec![0f32; beams + keep];
        merged[..beams].copy_from_slice(&finished_scores);
        for c in 0..keep {
            let mut s = score[c] / divisor;
            if full {
                s += EXCLUDE;
            }
            if !improvable {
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
                new_finished.push(std::mem::take(&mut finished[m]));
                new_is_finished[j] = is_finished[m];
            } else {
                let c = m - beams;
                let mut h = running[parent[c]].clone();
                h.push(token[c]);
                new_finished.push(h);
                new_is_finished[j] = ends[c] && c < beams;
            }
        }
        finished = new_finished;
        finished_scores = new_scores;
        is_finished = new_is_finished;

        let mut parents = vec![0usize; beams];
        let mut new_running = Vec::with_capacity(beams);
        for b in 0..beams {
            let c = next_beams[b];
            parents[b] = parent[c];
            let mut h = running[parent[c]].clone();
            h.push(token[c]);
            new_running.push(h);
            running_scores[b] = open_scores[c];
            last_tokens[b] = token[c];
        }
        running = new_running;
        d.reorder(&parents);
        length += 1;

        // can a running beam still beat the worst finished one?
        let hope_length = if n.early_stopping == EarlyStopping::Never && n.length_penalty > 0.0 {
            n.max_length - 1
        } else {
            length - 1
        };
        let hope = running_scores[0] / (hope_length as f64).powf(f64::from(n.length_penalty)) as f32;
        let worst = finished_scores.iter().copied().fold(f32::INFINITY, min_net);
        let mut better = false;
        for &f in &is_finished {
            better |= hope > if f { worst } else { EXCLUDE };
        }
        improvable &= better;
        let still_open = !(is_finished.iter().all(|&f| f) && n.early_stopping == EarlyStopping::Always);
        if !(improvable && still_open && !all_end) {
            return Ok(Hypothesis {
                tokens: std::mem::take(&mut finished[0]),
                score: finished_scores[0],
            });
        }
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

/// Prepares every row of the logits (`prepare(r, row)`) and finds the indexes of its `k` greatest values, the rows side by
/// side on the threads of the team.
pub(crate) fn top_of_rows(
    logits: &mut [f32],
    vocabulary: usize,
    k: usize,
    prepare: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> Vec<Vec<usize>> {
    let rows: Vec<Mutex<(&mut [f32], Vec<usize>)>> = logits
        .chunks_exact_mut(vocabulary)
        .map(|row| Mutex::new((row, Vec::new())))
        .collect();
    team::run(rows.len(), &|r| {
        // each row has a piece of its own, so nobody waits for the lock
        let mut place = rows[r].lock().unwrap_or_else(PoisonError::into_inner);
        let (row, best) = &mut *place;
        prepare(r, row);
        *best = top(row, k);
    });
    rows.into_iter()
        .map(|row| row.into_inner().unwrap_or_else(PoisonError::into_inner).1)
        .collect()
}

/// Indexes of the `k` greatest values, the greatest first; equal values keep their order.
pub(crate) fn top(values: &[f32], k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    let mut index = vec![0usize; k];
    let mut value = vec![0f32; k];
    let mut count = 0;
    for (i, &v) in values.iter().enumerate() {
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
        index[p] = i;
    }
    index.truncate(count);
    index
}

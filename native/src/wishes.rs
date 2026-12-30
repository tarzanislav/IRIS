//! A beam search for a translation with wishes – the same as `WishSearch.cs`: it contains wanted terms, each in one of its
//! forms – the model chooses the form and its place – and does without the words to avoid. Every hypothesis also tries to
//! begin a wanted form at each step. Hypotheses are compared only with those that have as much of the terms done as they
//! have (a hypothesis that has just begun a form would otherwise always lose to one that has not), and each such class
//! keeps its share of the beams. Only a translation with all the terms may end. Wanted forms are recognized in the text
//! itself, whatever tokens the model used for them.

use std::cmp::Ordering;

use crate::error::Error;

use super::config::SearchSettings;
use super::kernels;
use super::search::{top, Decoder, GoOn, Hypothesis};
use super::sentences::to_upper;
use super::team;
use super::tokenizer::MarianTokenizer;
use super::words::{met, AvoidedWords, Folded, TermEntry};
use super::Id;

/// The most terms of one sentence the search can look after.
pub const MAX_TERMS: usize = 8;

/// Rows (hypotheses side by side) for a number of terms: enough for every class to keep several (measured: more change
/// little); greedy translation gets fewer, but never one – a single one could not look for the place of a term.
pub fn rows(beams: usize, terms: usize) -> usize {
    (if beams == 1 { 4 } else { 8 }) + 2 * terms.min(3)
}

/// Whether a finished text contains all the terms.
pub fn contains_all(text: &str, terms: &[&TermEntry]) -> bool {
    met(&Folded::new(text), terms, 0, true) == all(terms)
}

/// The best translation with all the terms and none of the words to avoid, or nothing when none was found. `expected` is the
/// length (in tokens) of the model's own translation: tokens beyond it do not improve the average of a longer one – else
/// repeating an easy word would pay for a hard one.
pub fn find(
    session: &mut impl Decoder,
    settings: &SearchSettings,
    tokenizer: &MarianTokenizer,
    terms: &[&TermEntry],
    avoid: Option<&AvoidedWords>,
    expected: usize,
    go_on: GoOn,
) -> Result<Option<Hypothesis>, Error> {
    if terms.len() > MAX_TERMS {
        return Err(Error::Invalid(format!(
            "at most {MAX_TERMS} terms, not {}",
            terms.len()
        )));
    }
    let (rows, vocab, path, wanted) = (session.rows(), session.vocab_size(), session.path(), all(terms));
    let forms = Forms::new(tokenizer, terms);
    let mut running = vec![Row::default()];
    let mut finished: Vec<Hypothesis> = Vec::new();
    let mut last = vec![settings.start_id; rows];
    let max_length = (2 * expected + 10 * (terms.len() + 1)).min(settings.max_length - 1);
    for length in 1..=max_length {
        go_on(0)?;
        let logits = session.step(&last)?;
        // log-probabilities of the running rows and what the model likes best in each
        let logits = &mut logits[..running.len() * vocab];
        let best_tokens = team::each(logits.chunks_exact_mut(vocab), |_, values| {
            for &bad in &settings.bad_tokens {
                values[bad as usize] = f32::NEG_INFINITY;
            }
            kernels::log_softmax(path, values);
            top(values, 2 * rows)
        });
        let divisor = (length.min(expected) as f64).powf(f64::from(settings.length_penalty)) as f32;
        let mut classes: Vec<Vec<Candidate>> = (0..=2 * terms.len()).map(|_| Vec::new()).collect();
        for ((r, row), liked) in running.iter_mut().enumerate().zip(best_tokens) {
            let values = &logits[r * vocab..(r + 1) * vocab];
            // a running text has no word to avoid before its last word, so only that one has to be looked at
            let is_clean = |text: &Folded, from: usize, finished: bool| {
                !avoid.is_some_and(|words| words.stand_from(text, from, finished))
            };
            let written = row.text.len();
            if met(&row.text, terms, row.met, true) == wanted && is_clean(&row.text, written, true) {
                let mut tokens = row.tokens.clone();
                tokens.push(settings.eos_id);
                let score = (row.score + values[settings.eos_id as usize]) / divisor;
                finished.push(Hypothesis { tokens, score });
            }

            // what the model likes best, and a begun or a new form
            let mut tokens: Vec<Id> = liked.into_iter().map(|t| t as Id).collect();
            let mut add = |token: Id| {
                if !tokens.contains(&token) {
                    tokens.push(token);
                }
            };
            for node in row.form.into_iter().chain([ROOT]) {
                for &(token, child) in &forms.nodes[node].next {
                    if forms.nodes[child].terms & !row.met != 0 {
                        add(token);
                    }
                }
            }
            // a form just finished needs a token after it that does not go on with its word
            if row.form.is_some_and(|form| forms.nodes[form].ends) {
                best_boundaries(values, tokenizer, 4).into_iter().for_each(add);
            }

            for token in tokens {
                let value = values[token as usize];
                if token == settings.eos_id || value == f32::NEG_INFINITY {
                    continue;
                }
                // the text of the row with the token, taken back at the end
                row.text.push(&tokenizer.text_of(token));
                if is_clean(&row.text, written, false) {
                    let met = met(&row.text, terms, row.met, false);
                    let begun = row.form.and_then(|form| forms.child(form, token));
                    let form = begun
                        .or_else(|| forms.child(ROOT, token))
                        .filter(|&n| forms.nodes[n].terms & !met != 0);
                    let begun = form.map_or(0, |n| if forms.nodes[n].ends { 2 } else { 1 });
                    let done = 2 * met.count_ones() as usize + begun;
                    classes[done.min(2 * terms.len())].push(Candidate {
                        token,
                        score: row.score + value,
                        met,
                        form,
                        parent: r,
                    });
                }
                row.text.truncate(written);
            }
        }

        // the translations that ended are kept as many as there are beams; a running one that is already worse than the
        // best of them will not beat it
        finished.sort_by(|a, b| descending(a.score, b.score));
        finished.truncate(rows);
        let mut going = share(classes, rows);
        if let Some(best) = finished.first() {
            going.retain(|c| {
                !matches!(
                    (c.score / divisor).partial_cmp(&best.score),
                    Some(Ordering::Less | Ordering::Equal)
                )
            });
        }
        if going.is_empty() {
            break;
        }

        let kept = |r: usize| &going[r.min(going.len() - 1)];
        let parents: Vec<usize> = (0..rows).map(|r| kept(r).parent).collect();
        last = (0..rows).map(|r| kept(r).token).collect();
        session.reorder(&parents);
        running = going.iter().map(|c| c.follow(&running[c.parent], tokenizer)).collect();
    }
    Ok(finished.into_iter().next())
}

/// A hypothesis: its tokens and text, the terms it has, and the place in the tree of forms when it has begun one.
#[derive(Default)]
struct Row {
    tokens: Vec<Id>,
    text: Folded,
    score: f32,
    met: u32,
    form: Option<usize>,
}

/// A continuation of a row by one token.
struct Candidate {
    token: Id,
    score: f32,
    met: u32,
    form: Option<usize>,
    parent: usize,
}

impl Candidate {
    fn follow(&self, parent: &Row, tokenizer: &MarianTokenizer) -> Row {
        let mut row = Row {
            tokens: parent.tokens.clone(),
            text: parent.text.clone(),
            score: self.score,
            met: self.met,
            form: self.form,
        };
        row.tokens.push(self.token);
        row.text.push(&tokenizer.text_of(self.token));
        row
    }
}

const ROOT: usize = 0;

/// The tree of the tokens of all wanted forms.
struct Forms {
    nodes: Vec<Node>,
}

/// A place in the tree: where a token leads, the terms that lie below, whether a form ends here.
#[derive(Default)]
struct Node {
    next: Vec<(Id, usize)>,
    terms: u32,
    ends: bool,
}

impl Forms {
    fn new(tokenizer: &MarianTokenizer, terms: &[&TermEntry]) -> Self {
        let mut forms = Self {
            nodes: vec![Node::default()],
        };
        for (t, term) in terms.iter().enumerate() {
            for form in &term.targets {
                // as given and, for the start of a sentence, with a capital letter
                forms.add(tokenizer, form, t);
                let mut letters = form.chars();
                let capital: String = letters.next().map(to_upper).into_iter().chain(letters).collect();
                if capital != *form {
                    forms.add(tokenizer, &capital, t);
                }
            }
        }
        forms
    }

    fn add(&mut self, tokenizer: &MarianTokenizer, form: &str, term: usize) {
        let mut tokens = tokenizer.encode_target(form);
        tokens.pop();
        // a form with letters the model cannot write is no help
        if tokens.is_empty() || tokens.contains(&tokenizer.unk_id()) {
            return;
        }
        let mut node = ROOT;
        for token in tokens {
            node = self.child(node, token).unwrap_or_else(|| {
                let child = self.nodes.len();
                self.nodes.push(Node::default());
                self.nodes[node].next.push((token, child));
                child
            });
            self.nodes[node].terms |= 1 << term;
        }
        self.nodes[node].ends = true;
    }

    fn child(&self, node: usize, token: Id) -> Option<usize> {
        self.nodes[node]
            .next
            .iter()
            .find(|&&(t, _)| t == token)
            .map(|&(_, child)| child)
    }
}

fn all(terms: &[&TermEntry]) -> u32 {
    (1 << terms.len()) - 1
}

/// Greater first; equal ones keep their order in a stable sort.
fn descending(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

/// The most probable tokens that end the word before them.
fn best_boundaries(values: &[f32], tokenizer: &MarianTokenizer, count: usize) -> Vec<Id> {
    let mut best: Vec<usize> = Vec::with_capacity(count + 1);
    for v in 0..tokenizer.vocab_size().min(values.len()) {
        let is_better = best.len() < count || best.last().is_some_and(|&worst| values[v] > values[worst]);
        if is_better && tokenizer.starts_word(v as Id) {
            let mut at = best.len();
            while at > 0 && values[v] > values[best[at - 1]] {
                at -= 1;
            }
            best.insert(at, v);
            best.truncate(count);
        }
    }
    best.into_iter().map(|v| v as Id).collect()
}

/// Each class that has hypotheses gets an equal share of the rows; what a class does not need goes to the classes with more
/// of the terms done.
fn share(classes: Vec<Vec<Candidate>>, rows: usize) -> Vec<Candidate> {
    let mut classes: Vec<Vec<Candidate>> = classes.into_iter().rev().filter(|c| !c.is_empty()).collect();
    let mut taken = vec![0; classes.len()];
    let mut left = rows;
    while left > 0 {
        let before = left;
        for (taken, class) in taken.iter_mut().zip(&classes) {
            if left > 0 && *taken < class.len() {
                *taken += 1;
                left -= 1;
            }
        }
        if left == before {
            break;
        }
    }
    for (class, taken) in classes.iter_mut().zip(taken) {
        class.sort_by(|a, b| descending(a.score, b.score));
        class.truncate(taken);
    }
    classes.into_iter().flatten().collect()
}

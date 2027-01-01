//! The Marian transformer (MarianMT, OPUS-MT models): encoder and decoder with LayerNorm after the residual connection,
//! sinusoidal positions, embeddings × √d_model and one shared vocabulary whose embeddings are the output layer too.
//! Computes exactly what `MarianModel.cs` does (and the reference, Hugging Face transformers); the decoder remembers the
//! keys and values of earlier tokens (KV cache), so each further token costs only its own step.
//!
//! A session of the decoder ([`DecoderSession`]) has several rows side by side, each with its own encoded source and its own
//! length: the beams of one sentence, or of many. The result of a row does not depend on what is computed next to it.

use std::sync::Arc;

use crate::error::Error;

use super::adapter::{Adapter, LowRank};
use super::config::{Activation, MarianConfig};
use super::kernels::{self, KernelPath};
use super::matrix::Matrix;
use super::model_file::ModelFile;
use super::team;
use super::Id;

/// A dense layer y = x · Wᵀ + b (W `[outputs, inputs]`, float32 or int8); with a learned low-rank part also
/// + scale · (x · Aᵀ) · Bᵀ.
struct Dense {
    weights: Matrix,
    bias: Vec<f32>,
    learned: Option<(LowRank, f32)>,
}

impl Dense {
    fn apply(&self, path: KernelPath, x: &[f32], rows: usize, y: &mut Vec<f32>) {
        y.resize(rows * self.weights.rows(), 0.0);
        self.weights.linear(path, x, rows, Some(&self.bias), y);
        if let Some((low, scale)) = &self.learned {
            let mut h = vec![0f32; rows * low.a.rows()];
            low.a.linear(path, x, rows, None, &mut h);
            let mut delta = vec![0f32; y.len()];
            low.b.linear(path, &h, rows, None, &mut delta);
            kernels::add_scaled(y, &delta, *scale);
        }
    }
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

struct Attention {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    norm: Norm,
}

struct Ffn {
    up: Dense,
    down: Dense,
    norm: Norm,
}

struct EncoderLayer {
    attention: Attention,
    ffn: Ffn,
}

struct DecoderLayer {
    own: Attention,
    cross: Attention,
    ffn: Ffn,
}

/// A source sentence after the encoder: for every decoder layer, the keys and values of cross attention.
pub struct EncodedSource {
    length: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl EncodedSource {
    /// Tokens of the source sentence (the end of sentence included).
    pub fn length(&self) -> usize {
        self.length
    }
}

/// A Marian model loaded from an `.iris` file.
pub struct Marian {
    config: MarianConfig,
    embeddings: Matrix,
    output_bias: Vec<f32>,
    positions: Vec<f32>,
    encoder: Vec<EncoderLayer>,
    decoder: Vec<DecoderLayer>,
    embedding_scale: f32,
    path: KernelPath,
}

impl Marian {
    /// Loads a model of kind "marian" (tensors embed, out.bias, enc.N.*, dec.N.*), weights float32 or int8. Computes with the
    /// kernels for this processor ([`KernelPath::preferred`]).
    pub fn load(file: &ModelFile, config: &MarianConfig) -> Result<Self, Error> {
        let c = config;
        let (d, v) = (c.d_model, c.vocab_size);
        let dense = |name: &str, inputs: usize, outputs: usize| -> Result<Dense, Error> {
            Ok(Dense {
                weights: file.matrix(&format!("{name}.w"), outputs, inputs)?,
                bias: file.f32(&format!("{name}.b"), &[outputs])?,
                learned: None,
            })
        };
        let norm = |name: &str| -> Result<Norm, Error> {
            Ok(Norm {
                gain: file.f32(&format!("{name}.g"), &[d])?,
                bias: file.f32(&format!("{name}.b"), &[d])?,
            })
        };
        let attention = |name: &str| -> Result<Attention, Error> {
            Ok(Attention {
                q: dense(&format!("{name}.q"), d, d)?,
                k: dense(&format!("{name}.k"), d, d)?,
                v: dense(&format!("{name}.v"), d, d)?,
                o: dense(&format!("{name}.o"), d, d)?,
                norm: norm(&format!("{name}.ln"))?,
            })
        };
        let ffn = |name: &str, width: usize| -> Result<Ffn, Error> {
            Ok(Ffn {
                up: dense(&format!("{name}.1"), d, width)?,
                down: dense(&format!("{name}.2"), width, d)?,
                norm: norm(&format!("{name}.ln"))?,
            })
        };
        let encoder = (0..c.encoder_layers)
            .map(|i| {
                Ok(EncoderLayer {
                    attention: attention(&format!("enc.{i}.attn"))?,
                    ffn: ffn(&format!("enc.{i}.ffn"), c.encoder_ffn)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let decoder = (0..c.decoder_layers)
            .map(|i| {
                Ok(DecoderLayer {
                    own: attention(&format!("dec.{i}.self"))?,
                    cross: attention(&format!("dec.{i}.cross"))?,
                    ffn: ffn(&format!("dec.{i}.ffn"), c.decoder_ffn)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            embeddings: file.matrix("embed", v, d)?,
            output_bias: file.f32("out.bias", &[v])?,
            positions: kernels::positions(c.max_positions, d),
            encoder,
            decoder,
            embedding_scale: if c.scale_embedding {
                (d as f64).sqrt() as f32
            } else {
                1.0
            },
            config: config.clone(),
            path: KernelPath::preferred(),
        })
    }

    pub fn config(&self) -> &MarianConfig {
        &self.config
    }

    /// The kernels in use.
    pub fn path(&self) -> KernelPath {
        self.path
    }

    /// The same model with other kernels (tests, comparison of the arithmetics).
    pub fn set_path(&mut self, path: KernelPath) {
        self.path = path;
    }

    /// Adds what was learned for this model, in the place of an earlier adapter (the caller checks that the adapter belongs
    /// to the file of the model). An adapter that does not fit changes nothing.
    pub fn set_adapter(&mut self, adapter: Adapter) -> Result<(), Error> {
        let mut layers = adapter.layers;
        let mut used = 0;
        for (name, dense) in self.dense_layers() {
            if let Some(low) = layers.get(&name) {
                if low.a.columns() != dense.weights.columns() || low.b.rows() != dense.weights.rows() {
                    return Err(Error::Format(format!("the adapter does not fit the model: {name}")));
                }
                used += 1;
            }
        }
        if used != layers.len() {
            return Err(Error::Format("the adapter has layers the model does not have".into()));
        }
        for (name, dense) in self.dense_layers() {
            dense.learned = layers.remove(&name).map(|low| (low, adapter.scale));
        }
        Ok(())
    }

    /// Every dense layer with its name in the model file.
    fn dense_layers(&mut self) -> Vec<(String, &mut Dense)> {
        let mut all = Vec::new();
        fn attention(name: String, a: &mut Attention) -> [(String, &mut Dense); 4] {
            [("q", &mut a.q), ("k", &mut a.k), ("v", &mut a.v), ("o", &mut a.o)]
                .map(|(part, d)| (format!("{name}.{part}"), d))
        }
        fn ffn(name: String, f: &mut Ffn) -> [(String, &mut Dense); 2] {
            [(format!("{name}.1"), &mut f.up), (format!("{name}.2"), &mut f.down)]
        }
        for (i, layer) in self.encoder.iter_mut().enumerate() {
            all.extend(attention(format!("enc.{i}.attn"), &mut layer.attention));
            all.extend(ffn(format!("enc.{i}.ffn"), &mut layer.ffn));
        }
        for (i, layer) in self.decoder.iter_mut().enumerate() {
            all.extend(attention(format!("dec.{i}.self"), &mut layer.own));
            all.extend(attention(format!("dec.{i}.cross"), &mut layer.cross));
            all.extend(ffn(format!("dec.{i}.ffn"), &mut layer.ffn));
        }
        all
    }

    /// The encoder over the ids of a source sentence (as the tokenizer gives them, with the end of sentence).
    pub fn encode(&self, ids: &[Id]) -> Result<EncodedSource, Error> {
        Ok(self.encode_all(&[ids])?.remove(0))
    }

    /// The encoder over several source sentences in one pass: their tokens are rows of the same dense layers, so every row
    /// of weights read from memory serves all of them; attention stays within each sentence. Each sentence gets the same
    /// to the bit as alone.
    pub fn encode_all(&self, sources: &[&[Id]]) -> Result<Vec<EncodedSource>, Error> {
        let d = self.config.d_model;
        let mut starts = Vec::with_capacity(sources.len() + 1);
        starts.push(0);
        for ids in sources {
            if ids.is_empty() || ids.len() > self.config.max_positions {
                return Err(Error::Format(format!(
                    "the source sentence must have 1 to {} tokens, it has {}",
                    self.config.max_positions,
                    ids.len()
                )));
            }
            starts.push(starts[starts.len() - 1] + ids.len());
        }
        let n = starts[sources.len()];
        // the sentence of every token, as the range of its rows
        let mut sentences = Vec::with_capacity(n);
        for range in starts.windows(2) {
            sentences.extend(std::iter::repeat_n(range[0]..range[1], range[1] - range[0]));
        }
        let mut x = vec![0f32; n * d];
        let positions = sources.iter().flat_map(|ids| ids.iter().enumerate());
        for ((t, &id), row) in positions.zip(x.chunks_exact_mut(d)) {
            self.embed_token(id, t, row)?;
        }
        let mut p = Scratch::default();
        let mut context = vec![0f32; n * d];
        for layer in &self.encoder {
            let a = &layer.attention;
            a.q.apply(self.path, &x, n, &mut p.q);
            a.k.apply(self.path, &x, n, &mut p.k);
            a.v.apply(self.path, &x, n, &mut p.v);
            let (keys, values) = (&p.k, &p.v);
            let of_tokens = p.q.chunks_exact(d).zip(context.chunks_exact_mut(d)).zip(&sentences);
            team::each(of_tokens, |_, ((q, target), sentence)| {
                let (keys, values) = (&keys[sentence.start * d..], &values[sentence.start * d..]);
                let mut score = Vec::new();
                self.attention(
                    q,
                    keys,
                    values,
                    sentence.len(),
                    self.config.encoder_heads,
                    target,
                    &mut score,
                );
            });
            a.o.apply(self.path, &context, n, &mut p.y);
            self.residual(&mut x, &p.y, n, &a.norm);
            self.ffn(&layer.ffn, &x, n, &mut p);
            self.residual(&mut x, &p.y, n, &layer.ffn.norm);
        }
        let mut encoded: Vec<EncodedSource> = starts
            .windows(2)
            .map(|range| EncodedSource {
                length: range[1] - range[0],
                keys: Vec::with_capacity(self.decoder.len()),
                values: Vec::with_capacity(self.decoder.len()),
            })
            .collect();
        let (mut k, mut v) = (Vec::new(), Vec::new());
        for layer in &self.decoder {
            layer.cross.k.apply(self.path, &x, n, &mut k);
            layer.cross.v.apply(self.path, &x, n, &mut v);
            for (source, range) in encoded.iter_mut().zip(starts.windows(2)) {
                source.keys.push(k[range[0] * d..range[1] * d].to_vec());
                source.values.push(v[range[0] * d..range[1] * d].to_vec());
            }
        }
        Ok(encoded)
    }

    /// A decoder session without rows; [`DecoderSession::push`] adds them.
    pub fn session(&self) -> DecoderSession<'_> {
        DecoderSession {
            model: self,
            rows: Vec::new(),
            spare: Vec::new(),
            logits: Vec::new(),
            x: Vec::new(),
            context: Vec::new(),
            p: Scratch::default(),
        }
    }

    /// Vector of the token × scale + position.
    fn embed_token(&self, id: Id, position: usize, output: &mut [f32]) -> Result<(), Error> {
        if id as usize >= self.config.vocab_size {
            return Err(Error::Format(format!("token {id} is outside the vocabulary")));
        }
        let d = self.config.d_model;
        self.embeddings.row(id as usize, output);
        let p = &self.positions[position * d..(position + 1) * d];
        for (v, &p) in output.iter_mut().zip(p) {
            *v = *v * self.embedding_scale + p;
        }
        Ok(())
    }

    /// x = LayerNorm(x + y) – LayerNorm after the residual connection as in Marian.
    fn residual(&self, x: &mut [f32], y: &[f32], rows: usize, norm: &Norm) {
        let d = self.config.d_model;
        let of_rows = x[..rows * d].chunks_exact_mut(d).zip(y.chunks_exact(d));
        team::each(of_rows, |_, (x, y)| {
            kernels::add_to(x, y);
            kernels::layer_norm(x, 1, d, &norm.gain, &norm.bias, self.config.norm_epsilon);
        });
    }

    /// The feed-forward layer into `p.y` (the hidden layer in `p.h`).
    fn ffn(&self, f: &Ffn, x: &[f32], rows: usize, p: &mut Scratch) {
        f.up.apply(self.path, x, rows, &mut p.h);
        let activation = match self.config.activation {
            Activation::Swish => kernels::silu,
            Activation::Relu => kernels::relu,
        };
        let width = p.h.len() / rows;
        team::each(p.h.chunks_exact_mut(width), |_, row| activation(row));
        f.down.apply(self.path, &p.h, rows, &mut p.y);
    }

    /// Attention of one query over `count` keys and values (rows of d_model), head by head:
    /// softmax(q·k × head_size^-½) · v.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        count: usize,
        heads: usize,
        output: &mut [f32],
        score: &mut Vec<f32>,
    ) {
        let d = self.config.d_model;
        let size = d / heads;
        let scale = (1.0 / (size as f64).sqrt()) as f32;
        score.resize(count, 0.0);
        let s = &mut score[..];
        output.fill(0.0);
        for h in 0..heads {
            let q = &query[h * size..(h + 1) * size];
            for (j, sj) in s.iter_mut().enumerate() {
                let k = &keys[j * d + h * size..j * d + (h + 1) * size];
                *sj = kernels::dot(self.path, q, k) * scale;
            }
            kernels::softmax(s);
            let o = &mut output[h * size..(h + 1) * size];
            for (j, &sj) in s.iter().enumerate() {
                let v = &values[j * d + h * size..j * d + (h + 1) * size];
                kernels::add_scaled(o, v, sj);
            }
        }
    }
}

/// Working arrays of the computation (so that a step does not allocate them anew).
#[derive(Default)]
struct Scratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    y: Vec<f32>,
    h: Vec<f32>,
}

/// Decoding: hypotheses (rows), each with its source and with the keys and values of its own tokens. Rows of different
/// sentences and of different lengths go side by side, so that every row of weights read from memory serves all of them; a
/// finished sentence can be replaced by another one at any time. The logits of a step are valid until the next step (one
/// array per session).
pub struct DecoderSession<'a> {
    model: &'a Marian,
    rows: Vec<Row>,
    /// arrays of rows that have ended, for the next ones
    spare: Vec<Vec<f32>>,
    logits: Vec<f32>,
    x: Vec<f32>,
    context: Vec<f32>,
    p: Scratch,
}

struct Row {
    source: Arc<EncodedSource>,
    /// tokens decoded so far (the start token included)
    length: usize,
    /// \[layer\] → keys and values \[length, d_model\]
    layers: Vec<(Vec<f32>, Vec<f32>)>,
    /// working array of attention
    score: Vec<f32>,
}

impl DecoderSession<'_> {
    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }

    /// The kernels of the model.
    pub fn path(&self) -> KernelPath {
        self.model.path
    }

    /// Adds `rows` hypotheses of a source sentence that have no token yet (beams), after the rows that are there.
    pub fn push(&mut self, source: &Arc<EncodedSource>, rows: usize) {
        for _ in 0..rows {
            let layers = (0..self.model.decoder.len())
                .map(|_| (self.empty(), self.empty()))
                .collect();
            self.rows.push(Row {
                source: Arc::clone(source),
                length: 0,
                layers,
                score: Vec::new(),
            });
        }
    }

    fn empty(&mut self) -> Vec<f32> {
        let mut array = self.spare.pop().unwrap_or_default();
        array.clear();
        array
    }

    /// One step of the decoder for every row: the last token of the row → logits of the next token
    /// `[rows, vocabulary]`.
    pub fn step(&mut self, tokens: &[Id]) -> Result<&mut [f32], Error> {
        let m = self.model;
        let (rows, d, heads) = (self.rows(), m.config.d_model, m.config.decoder_heads);
        let path = m.path;
        if tokens.len() != rows {
            return Err(Error::Invalid(format!(
                "the decoder expects {rows} tokens, got {}",
                tokens.len()
            )));
        }
        if self.rows.iter().any(|row| row.length >= m.config.max_positions) {
            return Err(Error::Format(format!(
                "the translation is longer than {} tokens",
                m.config.max_positions
            )));
        }
        self.x.resize(rows * d, 0.0);
        self.context.resize(rows * d, 0.0);
        for ((row, &token), x) in self.rows.iter().zip(tokens).zip(self.x.chunks_exact_mut(d)) {
            m.embed_token(token, row.length, x)?;
        }
        let p = &mut self.p;
        for (l, layer) in m.decoder.iter().enumerate() {
            let a = &layer.own;
            a.q.apply(path, &self.x, rows, &mut p.q);
            a.k.apply(path, &self.x, rows, &mut p.k);
            a.v.apply(path, &self.x, rows, &mut p.v);
            team::each(
                self.rows.iter_mut().zip(self.context.chunks_exact_mut(d)),
                |r, (row, context)| {
                    let (keys, values) = &mut row.layers[l];
                    keys.extend_from_slice(&p.k[r * d..(r + 1) * d]);
                    values.extend_from_slice(&p.v[r * d..(r + 1) * d]);
                    let query = &p.q[r * d..(r + 1) * d];
                    m.attention(query, keys, values, row.length + 1, heads, context, &mut row.score);
                },
            );
            a.o.apply(path, &self.context, rows, &mut p.y);
            m.residual(&mut self.x, &p.y, rows, &a.norm);

            let c = &layer.cross;
            c.q.apply(path, &self.x, rows, &mut p.q);
            team::each(
                self.rows.iter_mut().zip(self.context.chunks_exact_mut(d)),
                |r, (row, context)| {
                    let (keys, values) = (&row.source.keys[l], &row.source.values[l]);
                    let query = &p.q[r * d..(r + 1) * d];
                    m.attention(query, keys, values, row.source.length, heads, context, &mut row.score);
                },
            );
            c.o.apply(path, &self.context, rows, &mut p.y);
            m.residual(&mut self.x, &p.y, rows, &c.norm);
            m.ffn(&layer.ffn, &self.x, rows, p);
            m.residual(&mut self.x, &p.y, rows, &layer.ffn.norm);
        }
        self.rows.iter_mut().for_each(|row| row.length += 1);
        let v = m.config.vocab_size;
        self.logits.resize(rows * v, 0.0);
        m.embeddings
            .linear(path, &self.x, rows, Some(&m.output_bias), &mut self.logits);
        Ok(&mut self.logits)
    }

    /// The new row r continues the hypothesis of the old row `parents[r]`: the keys and values go with it. The arrays of a
    /// parent continued by several rows go to the first of them, the others get copies in arrays of rows nobody continues.
    /// Fewer parents than rows = the rest has ended.
    pub fn reorder(&mut self, parents: &[usize]) {
        let is_same = parents.len() == self.rows() && parents.iter().enumerate().all(|(r, &p)| r == p);
        if is_same {
            return;
        }
        let mut old: Vec<Option<Row>> = self.rows.drain(..).map(Some).collect();
        let mut continued = vec![false; old.len()];
        parents.iter().for_each(|&p| continued[p] = true);
        for (row, _) in old.iter_mut().zip(continued).filter(|(_, continued)| !continued) {
            let layers = row.take().map_or(Vec::new(), |row| row.layers);
            self.spare
                .extend(layers.into_iter().flat_map(|(keys, values)| [keys, values]));
        }
        // copies first (the parent still in place), then moves
        let mut first = vec![usize::MAX; old.len()];
        let mut rows: Vec<Option<Row>> = Vec::with_capacity(parents.len());
        for (r, &p) in parents.iter().enumerate() {
            if first[p] == usize::MAX {
                first[p] = r;
                rows.push(None);
                continue;
            }
            let parent = old[p].as_ref().expect("a parent is a row");
            let mut copy = |array: &[f32]| {
                let mut copy = self.spare.pop().unwrap_or_default();
                copy.clear();
                copy.extend_from_slice(array);
                copy
            };
            rows.push(Some(Row {
                source: Arc::clone(&parent.source),
                length: parent.length,
                layers: parent
                    .layers
                    .iter()
                    .map(|(keys, values)| (copy(keys), copy(values)))
                    .collect(),
                score: Vec::new(),
            }));
        }
        for (p, r) in first.into_iter().enumerate().filter(|&(_, r)| r != usize::MAX) {
            rows[r] = old[p].take();
        }
        self.rows = rows.into_iter().flatten().collect();
    }
}

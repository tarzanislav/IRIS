//! The Marian transformer (MarianMT, OPUS-MT models): encoder and decoder with LayerNorm after the residual connection,
//! sinusoidal positions, embeddings × √d_model and one shared vocabulary whose embeddings are the output layer too.
//! Computes exactly what `MarianModel.cs` does (and the reference, Hugging Face transformers); the decoder remembers the
//! keys and values of earlier tokens (KV cache), so each further token costs only its own step.
//!
//! A session of the decoder ([`DecoderSession`]) has several rows side by side, each with its own encoded source: the
//! beams of one sentence (all rows the same source) or a batch of different sentences. The result of a row does not
//! depend on what is computed next to it.

use crate::error::Error;

use super::adapter::{Adapter, LowRank};
use super::config::{Activation, MarianConfig};
use super::kernels::{self, KernelPath};
use super::matrix::Matrix;
use super::model_file::ModelFile;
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
        let (n, d) = (ids.len(), self.config.d_model);
        if n == 0 || n > self.config.max_positions {
            return Err(Error::Format(format!(
                "the source sentence must have 1 to {} tokens, it has {n}",
                self.config.max_positions
            )));
        }
        let mut x = vec![0f32; n * d];
        for (t, (&id, row)) in ids.iter().zip(x.chunks_exact_mut(d)).enumerate() {
            self.embed_token(id, t, row)?;
        }
        let mut p = Scratch::default();
        let mut score = vec![0f32; n];
        let mut context = vec![0f32; n * d];
        for layer in &self.encoder {
            let a = &layer.attention;
            a.q.apply(self.path, &x, n, &mut p.q);
            a.k.apply(self.path, &x, n, &mut p.k);
            a.v.apply(self.path, &x, n, &mut p.v);
            for (q, target) in p.q.chunks_exact(d).zip(context.chunks_exact_mut(d)) {
                self.attention(q, &p.k, &p.v, n, self.config.encoder_heads, target, &mut score);
            }
            a.o.apply(self.path, &context, n, &mut p.y);
            self.residual(&mut x, &p.y, n, &a.norm);
            self.ffn(&layer.ffn, &x, n, &mut p);
            self.residual(&mut x, &p.y, n, &layer.ffn.norm);
        }
        let mut keys = Vec::with_capacity(self.decoder.len());
        let mut values = Vec::with_capacity(self.decoder.len());
        for layer in &self.decoder {
            let (mut k, mut v) = (Vec::new(), Vec::new());
            layer.cross.k.apply(self.path, &x, n, &mut k);
            layer.cross.v.apply(self.path, &x, n, &mut v);
            keys.push(k);
            values.push(v);
        }
        Ok(EncodedSource {
            length: n,
            keys,
            values,
        })
    }

    /// A decoder session with one row per source (a batch of sentences, or one sentence).
    pub fn session<'a>(&'a self, sources: Vec<&'a EncodedSource>) -> DecoderSession<'a> {
        DecoderSession::new(self, sources)
    }

    /// A decoder session with `rows` hypotheses of one source sentence (beams).
    pub fn sentence_session<'a>(&'a self, source: &'a EncodedSource, rows: usize) -> DecoderSession<'a> {
        DecoderSession::new(self, vec![source; rows])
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
        kernels::add_to(x, y);
        kernels::layer_norm(
            x,
            rows,
            self.config.d_model,
            &norm.gain,
            &norm.bias,
            self.config.norm_epsilon,
        );
    }

    /// The feed-forward layer into `p.y` (the hidden layer in `p.h`).
    fn ffn(&self, f: &Ffn, x: &[f32], rows: usize, p: &mut Scratch) {
        f.up.apply(self.path, x, rows, &mut p.h);
        match self.config.activation {
            Activation::Swish => kernels::silu(&mut p.h),
            Activation::Relu => kernels::relu(&mut p.h),
        }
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
        score: &mut [f32],
    ) {
        let d = self.config.d_model;
        let size = d / heads;
        let scale = (1.0 / (size as f64).sqrt()) as f32;
        let s = &mut score[..count];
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

/// Decoding: hypotheses (rows), each with its source and with the keys and values of its tokens. The logits of a step are
/// valid until the next step (one array per session).
pub struct DecoderSession<'a> {
    model: &'a Marian,
    sources: Vec<&'a EncodedSource>,
    /// tokens decoded so far (the start token included)
    length: usize,
    /// \[layer\]\[row\] → \[length, d_model\]
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
    logits: Vec<f32>,
    x: Vec<f32>,
    context: Vec<f32>,
    score: Vec<f32>,
    p: Scratch,
}

impl<'a> DecoderSession<'a> {
    fn new(model: &'a Marian, sources: Vec<&'a EncodedSource>) -> Self {
        let rows = sources.len();
        let layers = model.decoder.len();
        Self {
            model,
            sources,
            length: 0,
            keys: (0..layers).map(|_| vec![Vec::new(); rows]).collect(),
            values: (0..layers).map(|_| vec![Vec::new(); rows]).collect(),
            logits: Vec::new(),
            x: Vec::new(),
            context: Vec::new(),
            score: Vec::new(),
            p: Scratch::default(),
        }
    }

    pub fn rows(&self) -> usize {
        self.sources.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }

    /// The kernels of the model.
    pub fn path(&self) -> KernelPath {
        self.model.path
    }

    /// Tokens decoded so far (the start token of the decoder included).
    pub fn length(&self) -> usize {
        self.length
    }

    /// One step of the decoder for every row: the last token of the row → logits of the next token
    /// `[rows, vocabulary]`.
    pub fn step(&mut self, tokens: &[Id]) -> Result<&mut [f32], Error> {
        let m = self.model;
        let (rows, d, t) = (self.rows(), m.config.d_model, self.length);
        let path = m.path;
        if tokens.len() != rows {
            return Err(Error::Invalid(format!(
                "the decoder expects {rows} tokens, got {}",
                tokens.len()
            )));
        }
        if t >= m.config.max_positions {
            return Err(Error::Format(format!(
                "the translation is longer than {} tokens",
                m.config.max_positions
            )));
        }
        self.x.resize(rows * d, 0.0);
        for (r, &token) in tokens.iter().enumerate() {
            m.embed_token(token, t, &mut self.x[r * d..(r + 1) * d])?;
        }
        let longest = self.sources.iter().map(|z| z.length).max().unwrap_or(0);
        self.score.resize((t + 1).max(longest), 0.0);
        self.context.resize(rows * d, 0.0);
        let p = &mut self.p;
        for (l, layer) in m.decoder.iter().enumerate() {
            let a = &layer.own;
            a.q.apply(path, &self.x, rows, &mut p.q);
            a.k.apply(path, &self.x, rows, &mut p.k);
            a.v.apply(path, &self.x, rows, &mut p.v);
            for r in 0..rows {
                let (keys, values) = (&mut self.keys[l][r], &mut self.values[l][r]);
                keys.truncate(t * d);
                values.truncate(t * d);
                keys.extend_from_slice(&p.k[r * d..(r + 1) * d]);
                values.extend_from_slice(&p.v[r * d..(r + 1) * d]);
                m.attention(
                    &p.q[r * d..(r + 1) * d],
                    keys,
                    values,
                    t + 1,
                    m.config.decoder_heads,
                    &mut self.context[r * d..(r + 1) * d],
                    &mut self.score,
                );
            }
            a.o.apply(path, &self.context, rows, &mut p.y);
            m.residual(&mut self.x, &p.y, rows, &a.norm);

            let c = &layer.cross;
            c.q.apply(path, &self.x, rows, &mut p.q);
            for (r, source) in self.sources.iter().enumerate() {
                m.attention(
                    &p.q[r * d..(r + 1) * d],
                    &source.keys[l],
                    &source.values[l],
                    source.length,
                    m.config.decoder_heads,
                    &mut self.context[r * d..(r + 1) * d],
                    &mut self.score,
                );
            }
            c.o.apply(path, &self.context, rows, &mut p.y);
            m.residual(&mut self.x, &p.y, rows, &c.norm);
            m.ffn(&layer.ffn, &self.x, rows, p);
            m.residual(&mut self.x, &p.y, rows, &layer.ffn.norm);
        }
        self.length = t + 1;
        let v = m.config.vocab_size;
        self.logits.resize(rows * v, 0.0);
        m.embeddings
            .linear(path, &self.x, rows, Some(&m.output_bias), &mut self.logits);
        Ok(&mut self.logits)
    }

    /// Row r continues the hypothesis of row `parents[r]` (beams): the keys and values go with it. The arrays of a parent
    /// continued by several rows go to the first of them, the others get copies in the arrays of rows nobody continues –
    /// nothing new is allocated.
    pub fn reorder(&mut self, parents: &[usize]) {
        assert_eq!(parents.len(), self.rows(), "parents of the session");
        if parents.iter().enumerate().all(|(r, &p)| r == p) {
            return;
        }
        let rows = self.rows();
        let mut continued = vec![false; rows];
        for &p in parents {
            continued[p] = true;
        }
        self.sources = parents.iter().map(|&p| self.sources[p]).collect();
        for cache in [&mut self.keys, &mut self.values] {
            for layer in cache.iter_mut() {
                let mut old: Vec<Option<Vec<f32>>> = layer.drain(..).map(Some).collect();
                let mut free: Vec<Vec<f32>> = (0..rows)
                    .filter(|&r| !continued[r])
                    .map(|r| old[r].take().unwrap_or_default())
                    .collect();
                // copies first (the parent still in place), then moves
                let mut next_rows: Vec<Option<Vec<f32>>> = vec![None; rows];
                let mut first = vec![usize::MAX; rows];
                for (r, &p) in parents.iter().enumerate() {
                    if first[p] == usize::MAX {
                        first[p] = r;
                    } else {
                        let mut copy = free.pop().unwrap_or_default();
                        copy.clear();
                        copy.extend_from_slice(old[p].as_deref().unwrap_or_default());
                        next_rows[r] = Some(copy);
                    }
                }
                for (p, &r) in first.iter().enumerate() {
                    if r != usize::MAX {
                        next_rows[r] = old[p].take();
                    }
                }
                layer.extend(next_rows.into_iter().map(Option::unwrap_or_default));
            }
        }
    }

    /// Keeps only the rows `retain` (in this order) – a batch from which finished sentences drop out.
    pub fn retain(&mut self, retain: &[usize]) {
        self.sources = retain.iter().map(|&r| self.sources[r]).collect();
        for cache in [&mut self.keys, &mut self.values] {
            for layer in cache.iter_mut() {
                let mut old: Vec<Option<Vec<f32>>> = layer.drain(..).map(Some).collect();
                layer.extend(
                    retain
                        .iter()
                        .map(|&r| old[r].take().expect("a row of the session only once")),
                );
            }
        }
    }
}

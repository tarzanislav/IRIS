//! The shape of the line reader: the convolution blocks, the collapsing convolution to one row of features, the
//! bidirectional LSTM layers and the characters it reads – as `OcrShape.cs` and tools/ocr/model.py.

use iris_core::error::Error;
use iris_core::json::{Object, Value};

/// The characters of the IRIS OCR (Slovak, Czech, English and common signs) in the order of tools/ocr/charset.py: class
/// k + 1 is the character k, class 0 is the blank of CTC.
pub const DEFAULT_CHARSET: &str = concat!(
    "abcdefghijklmnopqrstuvwxyz",
    "áäčďéěíĺľňóôöŕřšťúůüýžëß",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "ÁÄČĎÉĚÍĹĽŇÓÔÖŔŘŠŤÚŮÜÝŽË",
    "0123456789",
    " .,;:!?-–—'\"„“”‚‘’()[]/\\%&*+=<>@#$€£§°…·•_|~^",
);

/// One convolution block: 3 × 3 convolution, batch normalization, ReLU and maybe max-pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcrBlock {
    pub channels: usize,
    /// Height and width of a window of the pooling; (1, 1) for none.
    pub pool: (usize, usize),
}

/// The shape of a line reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrShape {
    /// Rows of the picture of a line.
    pub height: usize,
    pub blocks: Vec<OcrBlock>,
    /// Channels of the one row the pictures are collapsed to.
    pub features: usize,
    /// Size of one direction of an LSTM layer.
    pub hidden: usize,
    /// LSTM layers, each in both directions.
    pub layers: usize,
    charset: Vec<char>,
}

impl Default for OcrShape {
    /// The reader as IRIS has it: 32 rows, blocks 32, 64, 128, 128, 192, 192, features 256, 2 × BiLSTM 192.
    fn default() -> Self {
        let blocks = [
            (32, (2, 2)),
            (64, (2, 2)),
            (128, (1, 1)),
            (128, (2, 1)),
            (192, (1, 1)),
            (192, (2, 1)),
        ];
        let blocks = blocks.map(|(channels, pool)| OcrBlock { channels, pool });
        Self::new(32, blocks.to_vec(), 256, 192, 2, DEFAULT_CHARSET)
    }
}

impl OcrShape {
    pub fn new(
        height: usize,
        blocks: Vec<OcrBlock>,
        features: usize,
        hidden: usize,
        layers: usize,
        charset: &str,
    ) -> Self {
        Self {
            height,
            blocks,
            features,
            hidden,
            layers,
            charset: charset.chars().collect(),
        }
    }

    /// The characters it reads, in the order of their classes (from class 1).
    pub fn charset(&self) -> &[char] {
        &self.charset
    }

    pub fn classes(&self) -> usize {
        self.charset.len() + 1
    }

    /// Rows left after the blocks: the height of the collapsing convolution.
    pub fn rows(&self) -> usize {
        self.blocks.iter().fold(self.height, |height, b| height / b.pool.0)
    }

    /// Columns of the picture in one frame (column step) of the reader.
    pub fn stride(&self) -> usize {
        self.blocks.iter().map(|b| b.pool.1).product()
    }

    /// The configuration as the model files keep it (of both kinds, so the C# reader reads it).
    pub fn to_json(&self) -> Object {
        let whole = |n: usize| Value::from(n);
        let blocks = self.blocks.iter().map(|b| {
            let mut block = Object::new();
            block.push("channels", whole(b.channels));
            let pool = match b.pool {
                (1, 1) => Value::Null,
                (height, width) => Value::Array(vec![whole(height), whole(width)]),
            };
            block.push("pool", pool);
            Value::Object(block)
        });
        let mut config = Object::new();
        config.push("height", self.height);
        config.push("blocks", Value::Array(blocks.collect()));
        config.push("features", self.features);
        config.push("hidden", self.hidden);
        config.push("layers", self.layers);
        config.push("charset", self.charset.iter().collect::<String>());
        config.push("blank", 0usize);
        config.push("input", "ink = 1 − gray / 255, height 32, width in proportion");
        config
    }

    pub fn from_json(config: &Object) -> Result<Self, Error> {
        let missing = |what: &str| Error::Format(format!("the shape of the line reader: {what} is missing or damaged"));
        let size = |value: Option<&Value>, what: &str| match value.and_then(Value::as_u64) {
            Some(n) if (1..=1 << 20).contains(&n) => Ok(n as usize),
            _ => Err(missing(what)),
        };
        let block = |value: &Value| {
            let block = value.as_object().ok_or_else(|| missing("blocks"))?;
            let pool = match block.get("pool").and_then(Value::as_array) {
                Some(pool) => (size(pool.first(), "pool")?, size(pool.get(1), "pool")?),
                None => (1, 1),
            };
            let channels = size(block.get("channels"), "channels")?;
            Ok(OcrBlock { channels, pool })
        };
        let blocks = config.get("blocks").and_then(Value::as_array);
        let blocks = blocks.ok_or_else(|| missing("blocks"))?.iter().map(block);
        let charset = config.get("charset").and_then(Value::as_str);
        let shape = Self::new(
            size(config.get("height"), "height")?,
            blocks.collect::<Result<_, Error>>()?,
            size(config.get("features"), "features")?,
            size(config.get("hidden"), "hidden")?,
            size(config.get("layers"), "layers")?,
            charset.ok_or_else(|| missing("charset"))?,
        );
        if shape.rows() == 0 {
            return Err(missing("height (the pooling leaves no row)"));
        }
        Ok(shape)
    }

    /// The class of every character of the text (none when the reader does not know it).
    pub fn encode(&self, text: &str) -> Vec<Option<usize>> {
        let class = |c| self.charset.iter().position(|&known| known == c).map(|k| k + 1);
        text.chars().map(class).collect()
    }

    /// The text with only the characters of the reader and single spaces, as clean() in tools/ocr/charset.py: special
    /// spaces, dashes and quotes are written the usual way, all the rest is dropped.
    pub fn clean(&self, text: &str) -> String {
        let mut clean = String::with_capacity(text.len());
        for c in text.chars() {
            let c = match c {
                '\u{a0}' | '\u{2009}' | '\u{202f}' | '\t' => ' ',
                '\u{2212}' | '\u{2010}' | '\u{2011}' => '-',
                '«' => '„',
                '»' => '“',
                '″' => '"',
                '′' => '\'',
                other => other,
            };
            if self.charset.contains(&c) && (c != ' ' || !(clean.is_empty() || clean.ends_with(' '))) {
                clean.push(c);
            }
        }
        clean.truncate(clean.trim_end_matches(' ').len());
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_shape() {
        let shape = OcrShape::default();
        assert_eq!((shape.classes(), shape.rows(), shape.stride()), (155, 2, 4));
        let mut known = shape.charset().to_vec();
        known.sort_unstable();
        known.dedup();
        assert_eq!(known.len(), 154, "every character once");
        assert_eq!(OcrShape::from_json(&shape.to_json()).unwrap(), shape);
    }

    #[test]
    fn damaged_shapes_are_refused() {
        let good = OcrShape::default().to_json();
        for name in ["height", "blocks", "features", "hidden", "layers", "charset"] {
            let mut config = Object::new();
            good.iter().for_each(|(n, v)| {
                config.push(n, if n == name { Value::Integer(-1) } else { v.clone() });
            });
            assert!(OcrShape::from_json(&config).is_err(), "{name}");
        }
    }

    #[test]
    fn texts() {
        let shape = OcrShape::default();
        assert_eq!(shape.encode("až€\u{4e00}")[..3], [Some(1), Some(48), Some(144)]);
        assert_eq!(shape.encode("\u{4e00}"), [None]);
        let clean = shape.clean(" \t«Kôň»\u{a0}  a\u{ad}no \u{2212} 5\u{2032}\u{4e00} ");
        assert_eq!(clean, "„Kôň“ ano - 5'");
    }
}

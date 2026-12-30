//! Errors of the core. The texts are for logs and developers; programs decide by the kind.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// A file could not be read.
    Io(std::io::Error),
    /// The content is damaged or does not fit together.
    Format(String),
    /// A valid content that this core does not support.
    Unsupported(String),
    /// The core was used wrongly, or a part of the task could not be done.
    Invalid(String),
    /// The caller stopped the translation.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Cancelled => f.write_str("the translation was cancelled"),
            Self::Format(text) | Self::Unsupported(text) | Self::Invalid(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

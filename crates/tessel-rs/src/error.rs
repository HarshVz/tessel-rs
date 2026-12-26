//! Structured error types for `tessel-rs`.

use std::fmt;

/// Error returned by index building, binary codec parsing, I/O, and checked search.
#[derive(Debug)]
pub enum TesselError {
    /// Invalid caller input (shape mismatch, invalid config parameter, wrong query dims).
    InvalidInput(String),
    /// Invalid or corrupted `.tssl` binary payload.
    InvalidFormat(String),
    /// Filesystem or mmap I/O failure.
    Io(std::io::Error),
}

impl fmt::Display for TesselError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TesselError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            TesselError::InvalidFormat(msg) => write!(f, "invalid .tssl format: {msg}"),
            TesselError::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for TesselError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TesselError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for TesselError {
    fn from(err: std::io::Error) -> Self {
        TesselError::Io(err)
    }
}

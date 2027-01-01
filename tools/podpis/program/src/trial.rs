//! In place of `windows.rs` on other systems, only so that the program can be tried there: **nothing is protected**,
//! the file says so, and no command takes real keys here.

use crate::owner::Secret;
use std::fs::File;
use std::io::{self, Read};

pub const REAL: bool = false;
pub const LAYER: &str = "skusobna-vrstva-bez-ochrany";

/// The same bytes and their sum, so that a file "of another computer" can be made by a change.
pub fn protect(data: &[u8]) -> io::Result<Vec<u8>> {
    let mark = data.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte));
    Ok([data, &[mark]].concat())
}

pub fn unprotect(data: &[u8]) -> io::Result<Vec<u8>> {
    let (_, rest) = data.split_last().ok_or(io::ErrorKind::InvalidData)?;
    if protect(rest)? == data {
        Ok(rest.to_vec())
    } else {
        Err(io::ErrorKind::InvalidData.into())
    }
}

pub fn random(buffer: &mut [u8]) -> io::Result<()> {
    File::open("/dev/urandom")?.read_exact(buffer)
}

pub fn hidden_line() -> io::Result<Secret> {
    Err(io::ErrorKind::Unsupported.into())
}

pub fn removable(_: char) -> bool {
    false
}

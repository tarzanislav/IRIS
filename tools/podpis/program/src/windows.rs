//! The calls of Windows, declared here so that no foreign crate is needed: the protection of the file with the main
//! pair (DPAPI), random bytes, a line from the console that is not shown, the kind of a drive. All `unsafe` of the
//! program is in this file.
#![allow(unsafe_code)]

use crate::owner::Secret;
use orchidea_kryptografia::zotri;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::ptr::{null, null_mut};

/// DATA_BLOB of dpapi.h.
#[repr(C)]
struct Blob {
    size: u32,
    data: *mut u8,
}

#[link(name = "crypt32")]
unsafe extern "system" {
    fn CryptProtectData(
        input: *const Blob,
        description: *const u16,
        entropy: *const Blob,
        reserved: *mut c_void,
        prompt: *mut c_void,
        flags: u32,
        output: *mut Blob,
    ) -> i32;
    fn CryptUnprotectData(
        input: *const Blob,
        description: *mut *mut u16,
        entropy: *const Blob,
        reserved: *mut c_void,
        prompt: *mut c_void,
        flags: u32,
        output: *mut Blob,
    ) -> i32;
}

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(algorithm: *mut c_void, buffer: *mut u8, size: u32, flags: u32) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LocalFree(memory: *mut c_void) -> *mut c_void;
    fn GetConsoleMode(console: *mut c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(console: *mut c_void, mode: u32) -> i32;
    fn ReadConsoleW(console: *mut c_void, text: *mut u16, size: u32, read: *mut u32, control: *mut c_void) -> i32;
    fn GetDriveTypeW(root: *const u16) -> u32;
}

const CRYPTPROTECT_UI_FORBIDDEN: u32 = 1;
const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 2;
const ENABLE_PROCESSED_INPUT: u32 = 1;
const ENABLE_LINE_INPUT: u32 = 2;
const DRIVE_REMOVABLE: u32 = 2;

/// Real keys may be made and used here.
pub const REAL: bool = true;
/// The name of the protection in the file with the main pair.
pub const LAYER: &str = "dpapi";
/// Keeps our data apart from what other programs of the same user protect.
const PURPOSE: &[u8] = b"IRIS podpisove kluce v1";

fn dpapi(data: &[u8], protect: bool) -> io::Result<Vec<u8>> {
    let size = u32::try_from(data.len()).map_err(io::Error::other)?;
    // the system only reads the inputs, although its structure has pointers to change
    let input = Blob {
        size,
        data: data.as_ptr().cast_mut(),
    };
    let entropy = Blob {
        size: PURPOSE.len() as u32,
        data: PURPOSE.as_ptr().cast_mut(),
    };
    let mut output = Blob {
        size: 0,
        data: null_mut(),
    };
    // SAFETY: both inputs point to live memory of the given size; the system fills the output; the rest may be null.
    let done = unsafe {
        if protect {
            CryptProtectData(
                &input,
                null(),
                &entropy,
                null_mut(),
                null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut output,
            )
        } else {
            CryptUnprotectData(
                &input,
                null_mut(),
                &entropy,
                null_mut(),
                null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut output,
            )
        }
    };
    if done == 0 || output.data.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the system returned a block of `output.size` bytes, ours to free exactly once after the copy.
    unsafe {
        let block = std::slice::from_raw_parts_mut(output.data, output.size as usize);
        let copy = block.to_vec();
        zotri(block);
        LocalFree(output.data.cast());
        Ok(copy)
    }
}

/// Only the same user of the same Windows opens it again.
pub fn protect(data: &[u8]) -> io::Result<Vec<u8>> {
    dpapi(data, true)
}

pub fn unprotect(data: &[u8]) -> io::Result<Vec<u8>> {
    dpapi(data, false)
}

pub fn random(buffer: &mut [u8]) -> io::Result<()> {
    let size = u32::try_from(buffer.len()).map_err(io::Error::other)?;
    // SAFETY: the buffer is live and has the given size; without an algorithm the flag names the system generator.
    let status = unsafe { BCryptGenRandom(null_mut(), buffer.as_mut_ptr(), size, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("BCryptGenRandom {status:#x}")))
    }
}

/// A line typed on the console and not shown. It comes from the console itself, never from a redirected input.
pub fn hidden_line() -> io::Result<Secret> {
    let console = OpenOptions::new().read(true).write(true).open("CONIN$")?;
    let handle = console.as_raw_handle();
    let mut before = 0;
    let mut text = [0u16; 512];
    let mut size = 0u32;
    // SAFETY: a live handle of the console; the buffer has the given number of characters; the former mode returns
    // before anything else happens.
    let (done, error) = unsafe {
        // the mode without ENABLE_ECHO_INPUT
        if GetConsoleMode(handle, &mut before) == 0
            || SetConsoleMode(handle, ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT) == 0
        {
            return Err(io::Error::last_os_error());
        }
        let done = ReadConsoleW(handle, text.as_mut_ptr(), text.len() as u32, &mut size, null_mut());
        let error = io::Error::last_os_error();
        SetConsoleMode(handle, before);
        (done, error)
    };
    println!();
    let typed = &text[..(size as usize).min(text.len())];
    let whole = typed.ends_with(&[u16::from(b'\n')]);
    // a character outside ASCII becomes a byte that no password may have
    let bytes = typed
        .iter()
        .filter(|&&c| c != 13 && c != 10)
        .map(|&c| u8::try_from(c).unwrap_or(0xff))
        .collect();
    let secret = Secret::new(bytes);
    text.fill(0);
    std::hint::black_box(&text);
    match (done, whole) {
        (0, _) => Err(error),
        (_, false) => Err(io::Error::other("prerušené alebo príliš dlhé")),
        _ => Ok(secret),
    }
}

/// Is it a drive with a medium that can be pulled out (a USB stick)?
pub fn removable(letter: char) -> bool {
    let root: Vec<u16> = format!("{letter}:\\\0").encode_utf16().collect();
    // SAFETY: a live text that ends with a zero.
    unsafe { GetDriveTypeW(root.as_ptr()) == DRIVE_REMOVABLE }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpapi_there_and_back() {
        let closed = protect(b"skusobny obsah").unwrap();
        assert!(
            !closed.windows(8).any(|part| part == b"skusobny"),
            "the content is readable"
        );
        assert_eq!(unprotect(&closed).unwrap(), b"skusobny obsah");
        let mut changed = closed.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert!(unprotect(&changed).is_err() && unprotect(b"nic").is_err());
    }

    /// By hand, on a console: `cargo test a_hidden_line -- --ignored --nocapture`
    #[test]
    #[ignore = "waits for a person"]
    fn a_hidden_line() {
        for (asked, expected) in [("skuska 123", &b"skuska 123"[..]), ("čaj", b"\xffaj")] {
            println!("Napíš  {asked}  a stlač Enter – nič z toho sa nesmie zobraziť:");
            assert_eq!(hidden_line().unwrap().bytes(), expected);
        }
    }

    #[test]
    fn the_system_drive_is_no_stick() {
        let drive = std::env::var("SystemDrive").unwrap().chars().next().unwrap();
        assert!(!removable(drive) && !removable('?'));
    }
}

//! The pin files of `tests/data`: each line is a key naming where a text came from and the SHA-256 of the text. A test compares the
//! lines it found with its file, naming each line that moved; to record the file again after a stated change, run the test with
//! `AERIE_RECORD_PINS=1`: the files are written by the test, never by hand.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

/// The lines `key digest` of the texts found, sorted.
pub fn lines(found: Vec<(String, String)>) -> Vec<String> {
    let mut lines: Vec<String> = found
        .into_iter()
        .map(|(key, text)| format!("{key} {}", codec::sha256::hex(text.as_bytes())))
        .collect();
    lines.sort_unstable();
    lines
}

/// The key and the digest of a pin line.
fn split(line: &str) -> (&str, &str) {
    line.split_once(' ').unwrap_or((line, ""))
}

/// Compares the lines found with the pin file `name`, or writes the file when `AERIE_RECORD_PINS` is set. A line that differs is named
/// by its key with the pinned digest and the found one, so a moved text is told from a new or a missing one.
pub fn pinned(name: &str, found: &[String]) {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    if std::env::var_os("AERIE_RECORD_PINS").is_some() {
        std::fs::write(&path, found.join("\n") + "\n").unwrap();
        return;
    }
    let text = std::fs::read_to_string(&path).expect("the pin file");
    let wanted: Vec<(&str, &str)> = text.lines().map(split).collect();
    let mut changed = vec![];
    for line in found {
        let (key, digest) = split(line);
        match wanted.iter().find(|(held, _)| *held == key) {
            None => changed.push(format!("not pinned: {key} {digest}")),
            Some((_, held)) if *held != digest => {
                changed.push(format!("moved: {key} {held} -> {digest}"));
            }
            Some(_) => {}
        }
    }
    for (key, _) in &wanted {
        if !found.iter().any(|line| split(line).0 == *key) {
            changed.push(format!("pinned, not written: {key}"));
        }
    }
    assert_eq!(changed, Vec::<String>::new(), "{name}");
}

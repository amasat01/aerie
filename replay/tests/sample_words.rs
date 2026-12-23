//! One word for one of the independent inputs of a launch: `sample`. The word `lane` is kept for an execution slot (a lane of a warp,
//! of a team, of a vector) and for the members of a group the user sizes. Two scans keep the tree to that line: no phrase that names
//! a sample as a lane stays in a source, and no quoted `lane` word (an IR order or scope value, a C++ order tag) stays outside the
//! files that name arrays of samples `lane`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use std::fs;
use std::path::{Path, PathBuf};

/// The folders of the repository the scans read, from its root.
const ROOTS: [&str; 6] = [
    "components",
    "backends",
    "replay/tests",
    "binding",
    "ci",
    "contract",
];

/// Phrases that name a sample as a lane, each read in lower case and not after a `p` (a plane).
const PHRASES: [&str; 17] = [
    "lane axis",
    "lane axes",
    "lane space",
    "lane set",
    "lane order",
    "lane index",
    "lane indices",
    "lane label",
    "lane extent",
    "flat lane",
    "winning lane",
    "lowest lane",
    "lane trips",
    "lane chunks",
    "per-lane input",
    "per-lane output",
    "per-lane read",
];

/// The quoted or tagged old words: an IR value in a string, in either quote or escaped, and the C++ order tag.
const OLD_WORDS: [&str; 5] = [
    "\"lane\"",
    "'lane'",
    "\\\"lane\\\"",
    "order::lane",
    "order::Lane",
];

/// The files that name an array or a case `lane` while it holds sample indices: the data of a recorded call and a test of the door.
const NAMING_SAMPLES_LANE: [&str; 2] = [
    "binding/test_door.py",
    "replay/tests/data/typed_calls.jsonl",
];

/// The names the sample words replaced, as the source states them.
const OLD_NAMES: [&str; 8] = [
    "GEMM_PER_LANE",
    "lane_fanin",
    "StageSpace::Lanes",
    "StepsRegime::Lanes",
    "\"regime\": \"lanes\"",
    "pub lanes: Option",
    "lanes_key_run",
    "\"per_lane\"",
];

/// The lines of `OLD_NAMES` that are no sample: the lanes one thread of a device serves, and the lanes of a fused entry (a third
/// meaning of the word).
const SLOTS_AND_FUSED: [(&str, &str); 2] = [
    ("backends/cuda/src/card.rs", "pub lanes: Option<i64>,"),
    (
        "components/lowering/src/lower/mod.rs",
        "pub lanes: Option<Vec<FusedLane>>,",
    ),
];

/// This file, which states the words it searches for.
const THIS_FILE: &str = "replay/tests/sample_words.rs";

/// Every file under `dir` whose extension is one of `extensions`.
fn files(dir: &Path, extensions: &[&str], out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            if !matches!(name.as_str(), "build" | "dist" | "target") {
                files(&path, extensions, out);
            }
        } else if path
            .extension()
            .is_some_and(|e| extensions.contains(&e.to_string_lossy().as_ref()))
        {
            out.push(path);
        }
    }
}

/// The repository root.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The files of the roots with one of `extensions`, as (path from the root, text).
fn texts(extensions: &[&str]) -> Vec<(String, String)> {
    let mut paths = vec![];
    for folder in ROOTS {
        files(&root().join(folder), extensions, &mut paths);
    }
    assert!(!paths.is_empty(), "no sources under {ROOTS:?}");
    paths
        .into_iter()
        .map(|path| {
            let shown = path
                .strip_prefix(root())
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let text = fs::read_to_string(&path).unwrap();
            (shown, text)
        })
        .filter(|(file, _)| file != THIS_FILE)
        .collect()
}

/// The phrases of `PHRASES` that `line` holds, each not after a `p`.
fn phrases_of(line: &str) -> Vec<&'static str> {
    let lower = line.to_lowercase();
    PHRASES
        .iter()
        .copied()
        .filter(|phrase| {
            lower
                .match_indices(phrase)
                .any(|(at, _)| !lower[..at].ends_with('p'))
        })
        .collect()
}

/// Every hit of `find` in `texts`, as `file:line: text`.
fn hits(texts: &[(String, String)], find: impl Fn(&str, &str) -> bool) -> Vec<String> {
    let mut out = vec![];
    for (file, text) in texts {
        for (n, line) in text.lines().enumerate() {
            if find(file, line) {
                out.push(format!("{file}:{}: {}", n + 1, line.trim()));
            }
        }
    }
    out
}

#[test]
fn the_scan_of_phrases_sees_a_sample_named_a_lane_and_not_a_plane_or_a_slot() {
    assert_eq!(phrases_of("over the lane axes"), ["lane axes"]);
    assert_eq!(phrases_of("A per-lane output"), ["per-lane output"]);
    assert_eq!(phrases_of("a plane axis is named"), Vec::<&str>::new());
    assert_eq!(
        phrases_of("the lanes of a warp, one lane of a team"),
        Vec::<&str>::new()
    );
}

#[test]
fn no_source_names_a_sample_with_a_phrase_that_says_lane() {
    let found = hits(&texts(&["rs", "c", "h"]), |_, line| {
        !phrases_of(line).is_empty()
    });
    assert_eq!(
        found,
        Vec::<String>::new(),
        "a sample is named lane in:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_old_quoted_lane_words_stay_only_in_the_files_that_name_arrays_of_samples_lane() {
    let found = hits(
        &texts(&["rs", "c", "h", "py", "json", "jsonl"]),
        |file, line| {
            !NAMING_SAMPLES_LANE.contains(&file) && OLD_WORDS.iter().any(|word| line.contains(word))
        },
    );
    assert_eq!(
        found,
        Vec::<String>::new(),
        "the old word lane is still quoted in:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_names_the_sample_words_replaced_are_gone_but_the_slot_and_the_fused_entry() {
    let found = hits(&texts(&["rs", "c", "h", "py"]), |file, line| {
        OLD_NAMES.iter().any(|name| line.contains(name))
            && !SLOTS_AND_FUSED.contains(&(file, line.trim()))
    });
    assert_eq!(
        found,
        Vec::<String>::new(),
        "a replaced name is still used in:\n{}",
        found.join("\n")
    );
}

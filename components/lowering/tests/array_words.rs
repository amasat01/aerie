//! The sentences of the lowering a front-end user can read say "array" for the user's own arrays and "scratch" for working
//! storage, never "plane". Each row is one sentence at its one owner, in the words a user reads.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure

/// The lowering's sources that own a sentence, with their text.
const OWNERS: [(&str, &str); 5] = [
    ("derived.rs", include_str!("../src/lower/derived.rs")),
    ("group.rs", include_str!("../src/lower/group.rs")),
    ("links.rs", include_str!("../src/lower/links.rs")),
    ("meta_fill.rs", include_str!("../src/lower/meta_fill.rs")),
    ("stages.rs", include_str!("../src/lower/stages.rs")),
];

/// Each reachable sentence: the owner, the sentence as a user reads it now, and the words it said before.
const SENTENCES: [(&str, &str, &str); 14] = [
    (
        "derived.rs",
        "only a taping twin has taped arrays",
        "only a taping twin has taped planes",
    ),
    (
        "group.rs",
        "state the key as a per-sample array",
        "state the key as a per-sample plane",
    ),
    (
        "group.rs",
        "a scratch array of wire type",
        "a scratch plane of wire type",
    ),
    (
        "links.rs",
        "the step array {} is not an integer",
        "the step plane {} is not an integer",
    ),
    (
        "links.rs",
        "{of} is not a real time array",
        "{of} is not a real time plane",
    ),
    (
        "links.rs",
        "{} is not of the time array's real type",
        "{} is not of the time plane's real type",
    ),
    (
        "meta_fill.rs",
        "declares no companion array {plane}",
        "declares no companion plane {plane}",
    ),
    (
        "meta_fill.rs",
        "a companion pair over the array {plane}",
        "a companion pair over the plane {plane}",
    ),
    (
        "meta_fill.rs",
        "a count over the array {plane}",
        "a count over the plane {plane}",
    ),
    (
        "meta_fill.rs",
        "a winner array over the array {plane}",
        "a winner plane over the plane {plane}",
    ),
    (
        "meta_fill.rs",
        "a scratch array of type {name}",
        "a team plane of type {name}",
    ),
    (
        "stages.rs",
        "the winner array of {ranked} holds sample numbers",
        "the winner plane of {ranked} holds sample numbers",
    ),
    (
        "stages.rs",
        "that no keyed array the kernel folds keeps",
        "that no keyed plane the kernel folds keeps",
    ),
    (
        "stages.rs",
        "an array read in place with a role or a type",
        "a plane read in place with a role or a type",
    ),
];

fn source_of(owner: &str) -> &'static str {
    OWNERS.iter().find(|(name, _)| *name == owner).unwrap().1
}

#[test]
fn every_sentence_a_user_can_reach_says_array_or_scratch_and_no_longer_says_plane() {
    let mut wrong = vec![];
    for (owner, now, before) in SENTENCES {
        let source = source_of(owner);
        if !source.contains(now) {
            wrong.push(format!("{owner}: lacks \"{now}\""));
        }
        if source.contains(before) {
            wrong.push(format!("{owner}: still says \"{before}\""));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

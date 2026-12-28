//! The host text of the ordered-sum shape, the one whose working rows once sat on the thread's stack, is compiled for this machine
//! and every function of its object keeps its frame static and small: the rows live in the scratch the runtime hands in, so the
//! entry and the whole chain of frames stay inside what the smallest platform thread leaves a body.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod common;
mod typed;
use std::process::Command;

/// The most the entry's own frame takes.
const ENTRY_FRAME_MAX: u64 = 128 * 1024;
/// The most every frame of the object takes together, the entry's included: a 512 KiB thread leaves the rest to the math library and
/// the runtime.
const CHAIN_MAX: u64 = 384 * 1024;

/// One line of a `-fstack-usage` report: the function's symbol, its bytes and its kind (`static`, `dynamic` or `bounded`).
fn frames(report: &str) -> Vec<(String, u64, String)> {
    report
        .lines()
        .map(|line| {
            let mut columns = line.split('\t');
            let place = columns.next().expect("a function");
            let bytes = columns
                .next()
                .expect("its bytes")
                .parse()
                .expect("a number");
            let kind = columns.next().expect("its kind").to_string();
            let name = place.rsplit(':').next().expect("a name").to_string();
            (name, bytes, kind)
        })
        .collect()
}

/// The entry's symbol and the stack-usage lines of one compiled unit.
type UnitFrames = (String, Vec<(String, u64, String)>);

/// The frames of the host text of every unit of the call `name` compiled at `level`, as the entry's symbol and the report of the
/// object, or none when a root of the headers or the compiler is not given to this run.
fn frames_of(name: &str, level: &str) -> Option<Vec<UnitFrames>> {
    let roots = ["AERIE_AETHER_SRC", "AERIE_EAGLE_SRC", "RAPTOR", "CXX"].map(std::env::var);
    let [Ok(aether), Ok(eagle), Ok(raptor), Ok(cxx)] = roots else {
        common::skipped(None, "the header roots or the compiler are not stated");
        return None;
    };
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("the fixture has no call {name}"));
    let answer = typed::lowered(&call, false);
    let mut found = vec![];
    for (at, written) in answer
        .units
        .iter()
        .filter_map(|u| u.texts.first())
        .enumerate()
    {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("frames_{name}{level}_{at}"));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("k.cpp");
        std::fs::write(&source, &written.text).unwrap();
        let built = Command::new(&cxx)
            .args([
                "-std=c++20",
                level,
                "-DAETHER_CPP_MODE",
                "-fstack-usage",
                "-c",
            ])
            .arg(format!("-I{aether}"))
            .arg(format!("-I{eagle}"))
            .arg(format!("-I{raptor}/rs/core/include"))
            .arg(format!("-I{aether}/tests/facts/cpu"))
            .arg("-o")
            .arg(dir.join("k.o"))
            .arg(&source)
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{name} {level} unit {at}: {}",
            String::from_utf8_lossy(&built.stderr)
        );
        let report = std::fs::read_to_string(dir.join("k.su")).expect("a stack-usage report");
        found.push((written.entry.clone(), frames(&report)));
    }
    Some(found)
}

#[test]
fn the_ordered_sum_host_unit_builds_with_static_frames_inside_the_bounds_of_a_small_thread() {
    for level in ["-O0", "-O3"] {
        let Some(units) = frames_of("ordered_sum_host", level) else {
            return;
        };
        assert!(!units.is_empty(), "the call has host texts");
        for (symbol, found) in units {
            assert!(
                found.iter().all(|(_, _, kind)| kind == "static"),
                "{level} {symbol}: {found:?}"
            );
            let entry = found
                .iter()
                .find(|(name, _, _)| *name == format!("{symbol}_host"))
                .unwrap_or_else(|| panic!("{level}: no entry {symbol} in {found:?}"));
            let chain: u64 = found.iter().map(|(_, bytes, _)| bytes).sum();
            println!("{symbol} {level}: entry {} B, chain {chain} B", entry.1);
            // an unoptimised body keeps every temporary apart; the bounds are those of the optimised build a library ships with
            if level == "-O3" {
                assert!(
                    entry.1 <= ENTRY_FRAME_MAX,
                    "{level} {symbol}: entry {} B",
                    entry.1
                );
                assert!(chain <= CHAIN_MAX, "{level} {symbol}: chain {chain} B");
            }
        }
    }
}

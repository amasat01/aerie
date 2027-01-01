//! The host text of the ordered-sum shape, the one whose working rows once sat on the thread's stack, is compiled for this machine
//! and every function of its object keeps a frame with a bound, and a small one: the rows live in the scratch the runtime hands in, so the
//! entry and the whole chain of frames stay inside what the smallest platform thread leaves a body. Built by the host library, each
//! unit's build answer measures the sum of its frames and the set of the library states it on the unit's host target record.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod common;
mod typed;
use aerie_lowering::tool;
use codec::json::{self, J};
use std::path::Path;
use std::process::Command;
use toolkit::stack_usage::{self, BOUNDED_KINDS};

/// The most the entry's own frame takes.
const ENTRY_FRAME_MAX: u64 = 128 * 1024;
/// The most every frame of the object takes together, the entry's included: a 512 KiB thread leaves the rest to the math library and
/// the runtime.
const CHAIN_MAX: u64 = 384 * 1024;

/// What a compiler may leave out of a frame it reports as `static`: gcc counts neither the realignment of the stack (up to 48 B)
/// nor the red zone below it (128 B). A bound is compared with the figure plus this much for each function of the object.
const UNREPORTED_PER_FUNCTION: u64 = 200;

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
        let lines = stack_usage::frames(&report).into_iter().map(|frame| {
            let frame = frame.expect("a line of a stack-usage report");
            (frame.function, frame.bytes, frame.kind)
        });
        found.push((written.entry.clone(), lines.collect()));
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
                found
                    .iter()
                    .all(|(_, _, kind)| BOUNDED_KINDS.contains(&kind.as_str())),
                "{level} {symbol}: {found:?}"
            );
            let entry = found
                .iter()
                .find(|(name, _, _)| *name == format!("{symbol}_host"))
                .unwrap_or_else(|| panic!("{level}: no entry {symbol} in {found:?}"));
            let chain: u64 = found.iter().map(|(_, bytes, _)| bytes).sum();
            let unreported = UNREPORTED_PER_FUNCTION * found.len() as u64;
            println!("{symbol} {level}: entry {} B, chain {chain} B", entry.1);
            // an unoptimised body keeps every temporary apart; the bounds are those of the optimised build a library ships with
            if level == "-O3" {
                assert!(
                    entry.1 + UNREPORTED_PER_FUNCTION <= ENTRY_FRAME_MAX,
                    "{level} {symbol}: entry {} B",
                    entry.1
                );
                assert!(
                    chain + unreported <= CHAIN_MAX,
                    "{level} {symbol}: chain {chain} B and {unreported} B a compiler may not report"
                );
            }
        }
    }
}

/// The host library's machine answer for this machine at the optimisation level `level`, none when it has no compiler.
fn host_machine(root: &Path, level: &str) -> Option<String> {
    let ask = format!(
        r#"{{"target": "host", "options": {{}}, "opt_level": "{level}", "root": "{}"}}"#,
        root.display()
    );
    let answer = tool::machine(&aerie_cpu_lib::Cpu, &ask).unwrap();
    match json::parse(&answer).unwrap().get("tools_absent") {
        Some(J::Str(_)) => None,
        _ => Some(answer),
    }
}

/// The sum of the frames of the stack-usage report the compile of `built` (a build answer) writes when it is run again by hand
/// in `dir`: the second column of every line, read without the library's grammar.
fn stack_compiled_again(built: &J, dir: &Path) -> u64 {
    let source = built
        .get("files")
        .and_then(|f| f.get(built.get("source")?.str()?))
        .and_then(J::str)
        .unwrap();
    let mut argv: Vec<String> = built
        .get("report")
        .and_then(|r| r.get("argv"))
        .unwrap()
        .arr()
        .iter()
        .map(|a| a.str().unwrap().to_string())
        .collect();
    for (flag, path) in [
        ("-c", source.to_string()),
        ("-o", dir.join("again.o").display().to_string()),
        ("-MF", dir.join("again.d").display().to_string()),
    ] {
        let at = argv.iter().position(|a| a == flag).unwrap();
        argv[at + 1] = path;
    }
    // the reference asks for the report itself, so it does not depend on the library's command stating the flag
    if !argv.iter().any(|a| a == "-fstack-usage") {
        argv.push("-fstack-usage".to_string());
    }
    let ran = Command::new(&argv[0]).args(&argv[1..]).output().unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    let report = std::fs::read_to_string(dir.join("again.su")).unwrap();
    report
        .lines()
        .map(|line| line.split('\t').nth(1).unwrap().parse::<u64>().unwrap())
        .sum()
}

/// The set text of the merged `answers` (a JSON list), as the link writes it.
fn set_text_of(answers: &str) -> String {
    let answers = json::parse(answers).unwrap();
    let (mut metas, mut counts) = (vec![], vec![]);
    for answer in answers.arr() {
        let units = answer.get("units").unwrap().arr();
        counts.push(units.len().to_string());
        metas.extend(
            units
                .iter()
                .map(|u| toolkit::wire::render(u.get("meta").unwrap())),
        );
    }
    let input = format!(
        r#"{{"units": [{}], "answers": [{}]}}"#,
        metas.join(","),
        counts.join(",")
    );
    aerie_lowering::lower::set_text(&input).unwrap()
}

/// The set of a library of the ordered-sum call states on each host unit's target record the sum of the frames of that unit's
/// own stack-usage report (the compile run again by hand is the reference), the same after the build is served from the store;
/// a link without the unit's build answer is refused by name; the unoptimised build states the larger stack.
#[test]
fn each_host_unit_of_a_set_states_the_sum_of_the_frames_its_own_compile_reports() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "ordered_sum_host")
        .unwrap();
    let answer = typed::lowered(&call, false);
    let answers = format!("[{}]", answer.to_json());
    assert!(
        !set_text_of(&answers).contains("host_stack_bytes"),
        "the lowering states no stack of its own"
    );
    let mut measured = vec![];
    for level in ["O0", "O3"] {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("set_frames_{level}"));
        let Some(machine) = host_machine(&root, level) else {
            common::skipped(None, "this machine has no host compiler");
            return;
        };
        let mut parts = vec![];
        for unit in answer.units.iter().filter(|u| !u.texts.is_empty()) {
            let ask = format!(
                r#"{{"name": {:?}, "key": "host", "text": {:?}, "machine": {machine:?}}}"#,
                unit.meta.name, unit.texts[0].text
            );
            let built =
                json::parse(&tool::build(&aerie_cpu_lib::Cpu, &ask, &root).unwrap()).unwrap();
            let stated = built
                .get("figures")
                .and_then(|f| f.get("stack_bytes"))
                .map(J::int);
            let dir = root.join(format!("again_{}", unit.meta.name));
            std::fs::create_dir_all(&dir).unwrap();
            let reference = stack_compiled_again(&built, &dir);
            assert_eq!(
                stated,
                Some(i64::try_from(reference).unwrap()),
                "{level} {}",
                unit.meta.name
            );
            let again =
                json::parse(&tool::build(&aerie_cpu_lib::Cpu, &ask, &root).unwrap()).unwrap();
            assert_eq!(
                (again.get("hit"), again.get("figures")),
                (Some(&J::Bool(true)), built.get("figures"))
            );
            let fact =
                format!(r#"M(name, "host_stack_bytes"), M(text, NULL), M(number, {reference})"#);
            measured.push((level, unit.meta.name.clone(), reference, fact));
            parts.push(toolkit::wire::render(&built));
        }
        let folded = tool::with_host_stacks(&format!("[{}]", parts.join(",")), &answers).unwrap();
        let set = set_text_of(&folded);
        for (_, name, _, fact) in measured.iter().filter(|(at, ..)| *at == level) {
            assert!(
                set.contains(fact),
                "{level} {name}: the set does not state {fact}"
            );
        }
        let why = tool::with_host_stacks("[]", &answers)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("has a host target \"host\" and no build answer states its stack"),
            "{why}"
        );
    }
    for (level, name, bytes, _) in &measured {
        println!("{name} {level}: stack {bytes} B");
    }
    let unoptimised: u64 = measured
        .iter()
        .filter(|(l, ..)| *l == "O0")
        .map(|(_, _, b, _)| *b)
        .max()
        .unwrap();
    let optimised: u64 = measured
        .iter()
        .filter(|(l, ..)| *l == "O3")
        .map(|(_, _, b, _)| *b)
        .max()
        .unwrap();
    assert!(
        unoptimised > optimised,
        "-O0 {unoptimised} B against -O3 {optimised} B"
    );
}

/// The build answers of the host units of `answer`, each stating a stack of `bytes`, as the parts of a link.
fn parts_stating(answer: &aerie_lowering::lower::request::KernelAnswer, bytes: i64) -> Vec<String> {
    answer
        .units
        .iter()
        .filter(|unit| !unit.texts.is_empty())
        .map(|unit| {
            format!(
                r#"{{"unit": {:?}, "target": "host", "figures": {{"stack_bytes": {bytes}}}}}"#,
                unit.meta.name
            )
        })
        .collect()
}

/// The link refuses by name build answers that do not fit the set: two for one unit and target, one for a unit or a target the
/// set holds no host record of, and a negative stack. One answer per host unit and target links.
#[test]
fn the_link_refuses_build_answers_that_do_not_fit_the_set_by_name() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "ordered_sum_host")
        .unwrap();
    let answer = typed::lowered(&call, false);
    let answers = format!("[{}]", answer.to_json());
    let good = parts_stating(&answer, 0);
    let refusal = |parts: &[String]| {
        tool::with_host_stacks(&format!("[{}]", parts.join(",")), &answers)
            .map_or_else(|why| why.to_string(), |_| "linked".to_string())
    };
    assert_eq!(refusal(&good), "linked");
    let twice = [good.clone(), vec![good[0].clone()]].concat();
    let stranger = [
        good.clone(),
        vec![good[0].replace("ordered_sum\"", "elsewhere\"")],
    ]
    .concat();
    let other_target = [
        good.clone(),
        vec![good[0].replace(r#""target": "host""#, r#""target": "far""#)],
    ]
    .concat();
    let negative = parts_stating(&answer, -1);
    let mut missed = vec![];
    for (parts, words) in [
        (
            twice,
            r#"link: two build answers state the stack of the unit "ordered_sum" for the target "host""#,
        ),
        (
            stranger,
            r#"link: a build answer states the stack of the unit "elsewhere" for the target "host", which the set holds no host record of"#,
        ),
        (
            other_target,
            r#"link: a build answer states the stack of the unit "ordered_sum" for the target "far", which the set holds no host record of"#,
        ),
        (
            negative,
            r#"link: the build answer of the unit "ordered_sum" for the target "host" states a stack of -1 bytes"#,
        ),
    ] {
        let why = refusal(&parts);
        if !why.contains(words) {
            missed.push(format!("{words}: {why}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

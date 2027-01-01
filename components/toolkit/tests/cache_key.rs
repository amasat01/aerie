//! What moves the key of a build and what does not, and how often a compiler is asked who it is: a changed flag, compiler or header
//! tree is a miss; a touched file and a repeated question are not. The compiler runs in a stated environment, which the key holds.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use codec::json::J;
use common::{fake_compiler, member, one_tool_table, runs, scratch, script};
use std::fs;
use std::path::Path;
use toolkit::{wire, Env, HeaderTree, Toolkit};

/// A toolkit over the compiler `fakecc` of `dir`, serving the header trees `trees`.
fn toolkit(dir: &Path, trees: &[HeaderTree]) -> Toolkit {
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    Toolkit::new(&one_tool_table("FAKE_CXX"), trees, env)
        .unwrap()
        .with_library("the library under test")
}

/// The build request of a unit with the flags `extra` and an include folder of the tree `t`.
fn request(extra: &[&str]) -> String {
    wire::render(&wire::obj(vec![
        ("name", wire::s("u")),
        ("text", wire::s("int x;")),
        (
            "template",
            wire::strs(&[
                "{compiler}",
                "-I{include:t}",
                "-c",
                "{source}",
                "-o",
                "{output}",
            ]),
        ),
        ("extra", wire::strs(extra)),
    ]))
}

/// Whether the build answered from the store.
fn hit(answer: &str) -> bool {
    matches!(member(answer, "hit"), J::Bool(true))
}

const TREE_A: HeaderTree = HeaderTree {
    name: "t",
    files: &[("a.h", b"int a;")],
};
const TREE_B: HeaderTree = HeaderTree {
    name: "t",
    files: &[("a.h", b"int b;")],
};

#[test]
fn a_changed_flag_is_a_miss_and_the_same_flags_again_are_a_hit() {
    let dir = scratch("key_flag");
    fake_compiler(&dir, "fakecc");
    let tk = toolkit(&dir, &[TREE_A]);
    let store = dir.join("store");
    assert!(!hit(&tk.build(&request(&["-O3"]), &store).unwrap()));
    assert!(!hit(&tk.build(&request(&["-O0"]), &store).unwrap()));
    assert!(hit(&tk.build(&request(&["-O3"]), &store).unwrap()));
    assert_eq!(runs(&dir), 2);
}

/// Oracle: the header tree's bytes are the include root's content; a folder with the same bytes is the same key.
#[test]
fn a_changed_header_tree_is_a_miss_and_the_same_bytes_are_a_hit() {
    let dir = scratch("key_tree");
    fake_compiler(&dir, "fakecc");
    let store = dir.join("store");
    let first = toolkit(&dir, &[TREE_A])
        .build(&request(&[]), &store)
        .unwrap();
    let same = toolkit(&dir, &[TREE_A])
        .build(&request(&[]), &store)
        .unwrap();
    let changed = toolkit(&dir, &[TREE_B])
        .build(&request(&[]), &store)
        .unwrap();
    assert!(!hit(&first) && hit(&same) && !hit(&changed));
    assert_eq!(runs(&dir), 2);
}

/// A compiler script whose version text is two lines, the second `second`; it counts its version questions in `dir/asked` and its
/// builds in `dir/runs`.
fn compiler_saying(dir: &Path, second: &str) {
    script(
        &dir.join("fakecc"),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo x >> \"{d}/asked\"; [ -f \"{d}/sleep\" ] && sleep \"$(cat \"{d}/sleep\")\"; echo 'fakecc 1.0'; echo '{second}'; exit 0; fi\n\
             echo run >> \"{d}/runs\"\nout=\"\"; prev=\"\"\n\
             for a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\necho built > \"$out\"\n",
            d = dir.display()
        ),
    );
}

fn asked(dir: &Path) -> usize {
    fs::read_to_string(dir.join("asked")).map_or(0, |t| t.lines().count())
}

/// Oracle: two releases of one compiler print one first line and differ in a later one, as distribution builds of one version do.
#[test]
fn a_compiler_that_differs_only_past_its_first_version_line_is_another_key() {
    let dir = scratch("key_compiler");
    compiler_saying(&dir, "built with patch a");
    let tk = toolkit(&dir, &[TREE_A]);
    let store = dir.join("store");
    assert!(!hit(&tk.build(&request(&[]), &store).unwrap()));
    compiler_saying(&dir, "built with patch b");
    assert!(!hit(&tk.build(&request(&[]), &store).unwrap()));
    assert_eq!(runs(&dir), 2);
}

#[test]
fn a_touched_compiler_is_asked_again_and_is_the_same_key() {
    let dir = scratch("key_touch");
    compiler_saying(&dir, "built with patch a");
    let tk = toolkit(&dir, &[TREE_A]);
    let store = dir.join("store");
    assert!(!hit(&tk.build(&request(&[]), &store).unwrap()));
    let touched = std::process::Command::new("touch")
        .arg(dir.join("fakecc"))
        .status()
        .unwrap();
    assert!(touched.success());
    assert!(hit(&tk.build(&request(&[]), &store).unwrap()));
    assert_eq!(runs(&dir), 1);
}

#[test]
fn a_compiler_is_asked_who_it_is_once_however_often_the_machine_is_stated() {
    let dir = scratch("probe_once");
    compiler_saying(&dir, "built with patch a");
    let tk = toolkit(&dir, &[]);
    for terms in ["\"a\"", "\"b\"", "\"a\""] {
        tk.machine(&format!("{{\"key_terms\":[{terms}]}}")).unwrap();
    }
    assert_eq!(asked(&dir), 1);
}

/// Oracle: the fake counts the questions it is asked, one counter per compiler folder.
#[test]
fn a_reset_forgets_the_answers_of_its_own_toolkit_only() {
    let (dir_a, dir_b) = (scratch("reset_own"), scratch("reset_other"));
    compiler_saying(&dir_a, "built with patch a");
    compiler_saying(&dir_b, "built with patch b");
    let (own, other) = (toolkit(&dir_a, &[]), toolkit(&dir_b, &[]));
    own.machine("{\"key_terms\":[\"k\"]}").unwrap();
    other.machine("{\"key_terms\":[\"k\"]}").unwrap();
    own.state("reset", &dir_a).unwrap();
    other.machine("{\"key_terms\":[\"k\"]}").unwrap();
    assert_eq!(
        asked(&dir_b),
        1,
        "a reset of another toolkit made this one ask again"
    );
    own.machine("{\"key_terms\":[\"k\"]}").unwrap();
    assert_eq!(
        asked(&dir_a),
        2,
        "a reset must make its own toolkit ask again"
    );
}

#[test]
fn a_replaced_compiler_never_answers_with_the_old_identity() {
    let dir = scratch("probe_replaced");
    compiler_saying(&dir, "built with patch a");
    let tk = toolkit(&dir, &[]);
    let key = || member(&tk.machine("{\"key_terms\":[\"k\"]}").unwrap(), "key");
    let old = key();
    compiler_saying(&dir, "built with a longer banner of patch b");
    let new = key();
    assert_ne!(old.str(), new.str());
    assert_eq!(asked(&dir), 2);
}

/// The machine ask that keeps the compiler's answers under the store of `dir`.
fn kept_ask(dir: &Path) -> String {
    format!(
        "{{\"key_terms\":[\"k\"],\"root\":\"{}\"}}",
        dir.join("store").display()
    )
}

/// Oracle: a process is a toolkit of its own; the fake counts the questions it is asked. Nothing the compiler answered is kept for
/// another process, since no property of the file it was started from says it is still the compiler behind it.
#[test]
fn a_new_process_asks_its_compiler_who_it_is_and_a_replaced_compiler_is_another_key() {
    let dir = scratch("probe_process");
    compiler_saying(&dir, "built with patch a");
    let first = member(&toolkit(&dir, &[]).machine(&kept_ask(&dir)).unwrap(), "key");
    let same = member(&toolkit(&dir, &[]).machine(&kept_ask(&dir)).unwrap(), "key");
    assert_eq!(
        asked(&dir),
        2,
        "a compiler's answer was kept across processes"
    );
    assert_eq!(first.str(), same.str());
    compiler_saying(&dir, "built with a longer banner of patch b");
    let replaced = member(&toolkit(&dir, &[]).machine(&kept_ask(&dir)).unwrap(), "key");
    assert_ne!(first.str(), replaced.str());
}

/// A compiler that writes into its output the values of `CPATH` and `FOO` as it sees them, and answers its version as `fakecc 1.0`.
fn compiler_reporting_environment(dir: &Path) {
    script(
        &dir.join("fakecc"),
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'fakecc 1.0'; exit 0; fi\n\
         out=\"\"; prev=\"\"\nfor a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\n\
         echo \"CPATH=$CPATH FOO=$FOO\" > \"$out\"\n",
    );
}

/// A toolkit over the compiler of `dir` under the variables of the test and `more`.
fn toolkit_under(dir: &Path, more: &[(&str, &str)]) -> Toolkit {
    let compiler = dir.join("fakecc");
    let mut pairs = vec![
        ("FAKE_CXX", compiler.to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ];
    pairs.extend_from_slice(more);
    Toolkit::new(
        &one_tool_table("FAKE_CXX"),
        &[TREE_A],
        Env::from_pairs(&pairs),
    )
    .unwrap()
    .with_library("the library under test")
}

/// What the object of a build says its compiler saw.
fn seen(answer: &str) -> String {
    let object = common::output_of(answer);
    fs::read_to_string(object).unwrap().trim().to_string()
}

/// Oracle: the compiler states what it saw; a variable the compiler reads and that the toolkit passes (`CPATH`) is part of the key,
/// so a build under another value is a miss that sees the other value; one the toolkit does not pass (`FOO`) never reaches the tool
/// and so never moves the key.
#[test]
fn the_environment_a_compiler_is_given_is_in_the_key_and_the_rest_never_reaches_it() {
    let dir = scratch("key_environment");
    compiler_reporting_environment(&dir);
    let store = dir.join("store");
    let build = |more: &[(&str, &str)]| {
        toolkit_under(&dir, more)
            .build(&request(&[]), &store)
            .unwrap()
    };
    let first = build(&[("CPATH", "/one")]);
    assert!(!hit(&first));
    assert_eq!(seen(&first), "CPATH=/one FOO=");
    let second = build(&[("CPATH", "/two")]);
    assert!(!hit(&second), "another CPATH was served the first object");
    assert_eq!(seen(&second), "CPATH=/two FOO=");
    let other = build(&[("CPATH", "/two"), ("FOO", "x")]);
    assert!(hit(&other), "a variable the tool never sees moved the key");
    assert_eq!(seen(&other), "CPATH=/two FOO=");
    let scratch_elsewhere = build(&[("CPATH", "/two"), ("TMPDIR", "/tmp")]);
    assert!(
        hit(&scratch_elsewhere),
        "the folder of the tool's temporary files moved the key"
    );
}

/// The key of the machine the toolkit over `table` states, under the variables `vars`.
fn machine_key(dir: &Path, table: &str, vars: &[(&str, &str)]) -> String {
    let compiler = dir.join("fakecc");
    let mut pairs = vec![("FAKE_CXX", compiler.to_str().unwrap())];
    pairs.extend_from_slice(vars);
    let tk = Toolkit::new(table, &[], Env::from_pairs(&pairs))
        .unwrap()
        .with_library("the library under test");
    member(&tk.machine(&kept_ask(dir)).unwrap(), "key")
        .str()
        .unwrap()
        .to_string()
}

/// Oracle: the table states the variables its tools are given; each of them, set, is another machine than unset, and a variable it
/// does not state never moves the key. Dropping a stated variable from the key turns the first assertion red.
#[test]
fn every_variable_the_table_states_is_a_term_of_the_machine_key() {
    let dir = scratch("key_stated_variables");
    compiler_saying(&dir, "fakecc 1.0");
    let table = r#"{"passed_variables":["STATED_ONE","STATED_TWO"],"tools":{"compiler":{"rules":[{"env":"FAKE_CXX","required":true}]}}}"#;
    let unset = machine_key(&dir, table, &[]);
    for name in ["STATED_ONE", "STATED_TWO"] {
        assert_ne!(
            machine_key(&dir, table, &[(name, "x")]),
            unset,
            "{name} is stated by the table and is not in the key"
        );
    }
    assert_eq!(
        machine_key(&dir, table, &[("UNSTATED", "x")]),
        unset,
        "a variable the table does not state moved the key"
    );
}

/// Oracle: a table that runs tools and states no variables is refused by name, not given a default list.
#[test]
fn a_table_that_states_no_passed_variables_is_refused_by_name() {
    let table = r#"{"tools":{"compiler":{"rules":[{"env":"FAKE_CXX","required":true}]}}}"#;
    let refused = Toolkit::new(table, &[], Env::from_pairs(&[("FAKE_CXX", "/bin/true")]))
        .unwrap()
        .with_library("the library under test")
        .machine("{\"key_terms\":[\"k\"]}")
        .unwrap_err();
    assert!(
        refused.message.contains("passed_variables"),
        "{}",
        refused.message
    );
}

/// The compiler `fakecc` of `dir` is a wrapper that runs the compiler its file `real` names; both real compilers print a version of
/// the same length, so the wrapper's path, size and modification time are those of any other day.
fn wrapper_over(dir: &Path, real: &str) {
    for (name, version) in [("real_a", "fakecc 1.0 a"), ("real_b", "fakecc 1.0 b")] {
        script(
            &dir.join(name),
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo '{version}'; exit 0; fi\n\
                 out=\"\"; prev=\"\"\nfor a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\necho built > \"$out\"\n"
            ),
        );
    }
    let wrapper = dir.join("fakecc");
    if !wrapper.exists() {
        script(
            &wrapper,
            &format!(
                "#!/bin/sh\nexec \"$(cat \"{}/real\")\" \"$@\"\n",
                dir.display()
            ),
        );
    }
    fs::write(dir.join("real"), dir.join(real).to_str().unwrap()).unwrap();
}

/// Oracle: a stub or wrapper stays the same file while the compiler behind it changes (an `xcode-select` switch, a shim), and a new
/// process is a new toolkit over the same store; what the compiler says it is decides, not the file it was started from.
#[test]
fn a_compiler_switched_behind_an_unchanged_wrapper_is_another_key_in_a_new_process() {
    let dir = scratch("key_wrapper");
    wrapper_over(&dir, "real_a");
    let ask = kept_ask(&dir);
    let first = member(&toolkit(&dir, &[]).machine(&ask).unwrap(), "key");
    wrapper_over(&dir, "real_b");
    let next = member(&toolkit(&dir, &[]).machine(&ask).unwrap(), "key");
    assert_ne!(
        first.str(),
        next.str(),
        "the old compiler's answer was served"
    );
}

/// A compiler that writes the text of its source's `#include` of `inc` and a make-style depfile naming `inc` (with a blank in its
/// path) beside the source, as `-MD -MF <file>` makes a real compiler do; the object holds what `inc` held when it ran.
fn compiler_reading(dir: &Path, inc: &Path) {
    script(
        &dir.join("fakecc"),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'fakecc 1.0'; exit 0; fi\n\
             out=\"\"; dep=\"\"; prev=\"\"\n\
             for a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; [ \"$prev\" = \"-MF\" ] && dep=\"$a\"; prev=\"$a\"; done\n\
             cat \"{inc}\" > \"$out\"\n\
             printf 'u.o: \\\\\\n {escaped}\\n' > \"$dep\"\n",
            inc = inc.display(),
            escaped = inc.display().to_string().replace(' ', "\\ ")
        ),
    );
}

/// A build request with a depfile place, the given places and the header folder place `{include:ext}` when `include` is set.
fn request_with(places: &[(&str, &str)], include: bool) -> String {
    let mut template = vec!["{compiler}", "-MD", "-MF", "{depfile}"];
    if include {
        template.push("-I{include:ext}");
    }
    template.extend(["-c", "{source}", "-o", "{output}"]);
    wire::render(&wire::obj(vec![
        ("name", wire::s("u")),
        ("text", wire::s("int x;")),
        ("template", wire::strs(&template)),
        (
            "places",
            wire::obj(places.iter().map(|(p, v)| (*p, wire::s(v))).collect()),
        ),
    ]))
}

/// Oracle: the fake compiler states in its depfile the one file it read; a build whose object holds that file's old bytes is not
/// the build of the file as it is now.
#[test]
fn a_file_the_compiler_read_and_stated_in_its_depfile_is_part_of_what_a_slot_answers_for() {
    let dir = scratch("key_depfile");
    let inc = dir.join("a system header.h");
    fs::write(&inc, "version one").unwrap();
    compiler_reading(&dir, &inc);
    let tk = toolkit_under(&dir, &[]);
    let store = dir.join("store");
    let first = tk.build(&request_with(&[], false), &store).unwrap();
    assert_eq!(seen(&first), "version one");
    assert!(hit(&tk.build(&request_with(&[], false), &store).unwrap()));
    fs::write(&inc, "version two").unwrap();
    let again = tk.build(&request_with(&[], false), &store).unwrap();
    assert!(
        !hit(&again),
        "a changed system header was served the old object"
    );
    assert_eq!(seen(&again), "version two");
    assert!(hit(&tk.build(&request_with(&[], false), &store).unwrap()));
}

/// Oracle: a place value is the text the tool is given; another text is another command.
#[test]
fn the_value_a_request_gives_a_place_is_in_the_key() {
    let dir = scratch("key_places");
    compiler_reading(&dir, &dir.join("inc.h"));
    fs::write(dir.join("inc.h"), "x").unwrap();
    let tk = toolkit_under(&dir, &[]);
    let store = dir.join("store");
    let build = |value: &str| {
        hit(&tk
            .build(&request_with(&[("arch", value)], false), &store)
            .unwrap())
    };
    assert!(!build("place-a"));
    assert!(build("place-a"));
    assert!(!build("place-b"));
}

/// Oracle: a header folder named by path is read by the compiler; the same path with other bytes in it is another key.
#[test]
fn a_header_folder_named_by_path_is_keyed_by_what_is_in_it() {
    let dir = scratch("key_folder");
    let folder = dir.join("ext");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("h.h"), "one").unwrap();
    compiler_reading(&dir, &folder.join("h.h"));
    let tk = toolkit_under(&dir, &[]);
    let store = dir.join("store");
    let places = [("include:ext", folder.to_str().unwrap())];
    assert!(!hit(&tk
        .build(&request_with(&places, true), &store)
        .unwrap()));
    // the depfile of the fake names the same file, so only the folder's digest can tell a header it did not name
    fs::write(folder.join("other.h"), "new").unwrap();
    assert!(!hit(&tk
        .build(&request_with(&places, true), &store)
        .unwrap()));
}

/// A toolkit over the compiler `fakecc` of `dir` that belongs to the library `identity`.
fn toolkit_of(dir: &Path, identity: &str) -> Toolkit {
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env)
        .unwrap()
        .with_library(identity)
}

/// The link request of the parts `parts` (build answers) with the fake compiler as the linker.
fn link_request(parts: &[&str]) -> String {
    let template = wire::strs(&["{compiler}", "{objects}", "-o", "{output}"]);
    wire::render(&wire::obj(vec![
        ("name", wire::s("l")),
        (
            "parts",
            J::Arr(
                parts
                    .iter()
                    .map(|p| wire::parse("a part", p).unwrap())
                    .collect(),
            ),
        ),
        (
            "link",
            wire::obj(vec![("linux", template.clone()), ("macos", template)]),
        ),
    ]))
}

#[test]
fn the_library_identity_is_the_first_key_term_of_a_unit_and_a_link_slot() {
    let dir = scratch("key_library");
    fake_compiler(&dir, "fakecc");
    let store = dir.join("store");
    let (one, other) = (
        toolkit_of(&dir, "library one"),
        toolkit_of(&dir, "library two"),
    );
    let unit = common::unit("u", "int x;");
    let first = one.build(&unit, &store).unwrap();
    let again = one.build(&unit, &store).unwrap();
    let elsewhere = other.build(&unit, &store).unwrap();
    assert!(hit(&again), "the same library and request is the same slot");
    assert!(!hit(&elsewhere), "another library is served its own unit");
    assert_ne!(member(&first, "key").str(), member(&elsewhere, "key").str());
    let linked = one.link(&link_request(&[&first]), &store).unwrap();
    let relinked = one.link(&link_request(&[&first]), &store).unwrap();
    let linked_elsewhere = other.link(&link_request(&[&first]), &store).unwrap();
    assert!(hit(&relinked));
    assert!(
        !hit(&linked_elsewhere),
        "another library is served its own link"
    );
    assert_ne!(
        member(&linked, "key").str(),
        member(&linked_elsewhere, "key").str()
    );
}

#[test]
fn a_toolkit_that_states_no_library_identity_keys_no_slot() {
    let dir = scratch("key_no_library");
    fake_compiler(&dir, "fakecc");
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    let tk = Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env).unwrap();
    let refused = tk
        .build(&common::unit("u", "int x;"), &dir.join("store"))
        .unwrap_err();
    assert!(
        refused.message.contains("no library identity"),
        "{}",
        refused.message
    );
}

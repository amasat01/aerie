//! Check 9 of the generator: a host node's callables are reached only where the rule at `Handle` in door.c allows. The checked-in
//! face must be green; each plant in a copy of `binding/template/door.c` must turn it red naming what it breaks.
use std::path::{Path, PathBuf};
use std::process::Command;

/// The template folder of the binding, one folder above this crate.
fn template() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../template")
}

/// A plant: its case name, the change it makes to `door.c` and the words the red must hold.
type Plant<'a> = (&'a str, fn(String) -> String, &'a str);

/// Runs check 9 over a copy of the template whose `door.c` is `change` of the checked-in text, in a fresh folder named `case`;
/// returns whether it passed and its output.
fn check(case: &str, change: impl Fn(String) -> String) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("aerie_callables_{}_{case}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let text = std::fs::read_to_string(template().join("door.c"))
        .unwrap_or_else(|e| panic!("door.c: {e}"));
    std::fs::write(dir.join("door.c"), change(text)).unwrap_or_else(|e| panic!("door.c: {e}"));
    let run = Command::new(env!("CARGO_BIN_EXE_gen"))
        .arg("--callables")
        .arg("--template")
        .arg(&dir)
        .output()
        .unwrap_or_else(|e| panic!("gen: {e}"));
    std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let text =
        String::from_utf8_lossy(&run.stdout).into_owned() + &String::from_utf8_lossy(&run.stderr);
    (run.status.success(), text)
}

#[test]
fn the_checked_in_face_reaches_the_callables_only_where_the_rule_allows() {
    let (green, text) = check("none", |text| text);
    assert!(green && text.contains("CALLABLES GREEN"), "{text}");
}

#[test]
fn a_read_where_the_rule_does_not_allow_it_turns_check_9_red_naming_its_function() {
    let plants: [Plant; 2] = [
        (
            "planted",
            |text| text + "\nstatic void late(Callables* c) { Py_CLEAR(c->fn); }\n",
            "late reaches ->fn of a callables object",
        ),
        (
            "vjp",
            |text| text + "\nstatic PyObject* peek(Callables* c) { return c->vjp; }\n",
            "peek reaches ->vjp of a callables object",
        ),
    ];
    for (case, change, words) in &plants {
        let (green, text) = check(case, change);
        assert!(
            !green && text.contains("CALLABLES RED") && text.contains(words),
            "{case}: {text}"
        );
    }
}

#[test]
fn a_call_that_reads_before_it_holds_is_red_and_a_check_that_finds_no_access_is_red() {
    let (green, text) = check("unheld", |text| {
        text.replace("callables_hold(node)", "callables_get(node)")
    });
    assert!(!green && text.contains("before callables_hold"), "{text}");
    // a rename of the member leaves nothing to examine: red, not green
    let (green, text) = check("renamed", |text| {
        text.replace("->vjp", "->vjp_").replace("->fn", "->fn_")
    });
    assert!(!green && text.contains("CALLABLES RED"), "{text}");
}

#[test]
fn a_call_that_lets_go_of_the_callable_before_the_call_or_a_handle_made_without_keeps_is_red() {
    let (green, text) = check("early", |text| {
        text.replace("Py_DECREF(callable);\n    return status;", "return status;")
            .replace(
                "PyObject* made      = PyList_New(0);",
                "Py_DECREF(callable);\n    PyObject* made = PyList_New(0);",
            )
    });
    assert!(!green && text.contains("releases its reference"), "{text}");
    let (green, text) = check("plain", |text| {
        text + "\nstatic PyObject* plain(Door* d, void* g) { return handle_make(d, KIND_GRAPH, g); }\n"
    });
    assert!(!green && text.contains("use handle_make_keeping"), "{text}");
}

#[test]
fn an_empty_keeps_literal_a_kind_in_a_variable_and_another_first_argument_are_red() {
    let plants: [Plant; 3] = [
        (
            "empty",
            |text| {
                text + "\nstatic PyObject* e(Door* d, void* g) { return handle_make_keeping(d, KIND_GRAPH, g, (Keeps){ NULL, 0 }); }\n"
            },
            "with an empty keeps list",
        ),
        (
            "variable",
            |text| {
                text + "\nstatic PyObject* v(Door* d, Kind k, void* g) { return handle_make(d, k, g); }\n"
            },
            "kind `k`",
        ),
        (
            "other",
            |text| {
                text + "\nstatic PyObject* o(Door* e, void* g) { return handle_make(e, KIND_RUNNER, g); }\n"
            },
            "kind `KIND_RUNNER`",
        ),
    ];
    for (case, change, words) in &plants {
        let (green, text) = check(case, change);
        assert!(!green && text.contains(words), "{case}: {text}");
    }
}

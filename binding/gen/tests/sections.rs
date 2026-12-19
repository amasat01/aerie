//! Check 9 of the generator: the accesses of a host node's callables and of a handle's owned list sit in the records section. The
//! checked-in face must be green; each plant in a copy of `binding/template/door.c` must turn it red naming its function.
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
    let dir = std::env::temp_dir().join(format!("aerie_sections_{}_{case}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let text = std::fs::read_to_string(template().join("door.c"))
        .unwrap_or_else(|e| panic!("door.c: {e}"));
    std::fs::write(dir.join("door.c"), change(text)).unwrap_or_else(|e| panic!("door.c: {e}"));
    let run = Command::new(env!("CARGO_BIN_EXE_gen"))
        .arg("--sections")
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
fn the_checked_in_face_keeps_every_access_in_the_records_section() {
    let (green, text) = check("none", |text| text);
    assert!(green && text.contains("SECTIONS GREEN"), "{text}");
}

#[test]
fn an_access_outside_the_section_turns_check_9_red_naming_its_function() {
    let plants: [Plant; 2] = [
        (
            "planted",
            |text| text + "\nstatic void late(HostNode* n) { Py_CLEAR(n->fn); }\n",
            "late reaches ->fn outside the records section",
        ),
        (
            "owned",
            |text| text + "\nstatic Py_ssize_t count(Handle* h) { return h->n_owned; }\n",
            "count reaches ->n_owned outside the records section",
        ),
    ];
    for (case, change, words) in &plants {
        let (green, text) = check(case, change);
        assert!(
            !green && text.contains("SECTIONS RED") && text.contains(words),
            "{case}: {text}"
        );
    }
}

#[test]
fn a_function_that_loses_its_section_is_red_and_a_check_that_finds_no_access_is_red() {
    // the two paths the race lies between lose their section: the clear walks the nodes bare
    let (green, text) = check("clear", |text| {
        let at = text.find("static int Handle_clear").expect("Handle_clear");
        let (head, tail) = text.split_at(at);
        head.to_string()
            + &tail
                .replacen("SECTION_BEGIN(", "(void)(", 1)
                .replacen("SECTION_END", "", 1)
    });
    assert!(!green && text.contains("Handle_clear"), "{text}");
    // a rename of the member leaves nothing to examine: red, not green
    let (green, text) = check("renamed", |text| {
        text.replace("->vjp", "->vjp_")
            .replace("->fn;", "->fn_;")
            .replace("->fn)", "->fn_)")
            .replace("->owned", "->owned_")
            .replace("->n_owned", "->n_owned_")
    });
    assert!(!green && text.contains("SECTIONS RED"), "{text}");
}

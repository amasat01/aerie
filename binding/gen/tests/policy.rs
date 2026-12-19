//! Check 7 of the generator: the hand-written face holds no policy. Each pattern planted in a copy of `binding/template` must turn
//! the check red naming its rule, and the checked-in face must be green.
use std::path::{Path, PathBuf};
use std::process::Command;

/// The template folder of the binding, one folder above this crate.
fn template() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../template")
}

/// Runs check 7 over a copy of the template whose `file` has `planted` appended, in a fresh folder named `case`; returns whether
/// it passed and its output.
fn check(case: &str, file: &str, planted: &str) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("aerie_policy_{}_{case}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for name in ["types.c", "module.h", "door.c"] {
        let from = template().join(name);
        let mut text =
            std::fs::read_to_string(&from).unwrap_or_else(|e| panic!("{}: {e}", from.display()));
        if name == file {
            text.push_str(planted);
        }
        std::fs::write(dir.join(name), text).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    let run = Command::new(env!("CARGO_BIN_EXE_gen"))
        .arg("--policy")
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
fn the_checked_in_face_holds_no_policy() {
    let (green, text) = check("none", "door.c", "");
    assert!(green && text.contains("POLICY GREEN"), "{text}");
}

#[test]
fn each_planted_policy_pattern_turns_check_7_red() {
    let plants = [
        ("loader", "door.c", "static void f(void) { ob_close(0); }\n", "calls the loader entry ob_close"),
        ("device", "door.c", "static int g(void) { return kDLROCM; }\n", "names the device type kDLROCM"),
        ("word", "types.c", "static const char* w = \"CUDA\";\n", "the quoted target or platform word \"CUDA\""),
        ("host", "door.c", "static const char* h = \"host\";\n", "the quoted target or platform word \"host\""),
        ("embedded", "module.h", "static const char* e = \"embeddedc\";\n", "platform word \"embeddedc\""),
        ("environment", "door.c", "static char* v(void) { return getenv(\"X\"); }\n", "reads the environment (getenv)"),
        ("library", "door.c", "static const char* l = \"libaerie_cpu.dylib\";\n", "the library file name"),
        ("shared", "types.c", "static const char* s = \"x.so\";\n", "the library file name \"x.so\""),
        (
            "conversion",
            "door.c",
            "static long n(PyObject* o) { return PyLong_AsLong(o); }\n",
            "PyLong_AsLong outside the checked conversions",
        ),
        (
            "trampoline",
            "door.c",
            "static void late(void* user) { PyObject* f = user; PyGILState_STATE g = PyGILState_Ensure(); \
             Py_DECREF(f); PyGILState_Release(g); }\n\
             static struct eg_host_node_desc planted = { .release = late };\n",
            "the host callback late does not take the interpreter lock",
        ),
    ];
    for (case, file, planted, words) in plants {
        let (green, text) = check(case, file, planted);
        assert!(
            !green && text.contains("POLICY RED") && text.contains(words),
            "{case}: {text}"
        );
    }
}

#[test]
fn a_pattern_in_a_comment_is_not_policy() {
    let (green, text) = check(
        "comment",
        "door.c",
        "/* ob_close(lib); getenv(\"cuda\"); kDLCUDA */\n// \"cpu\"\n",
    );
    assert!(green, "{text}");
}

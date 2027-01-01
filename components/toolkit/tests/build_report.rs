//! What a build's report keeps of the compiler's words: the text of its warnings and notes, so a user can read what the compiler
//! said without building again, and the same text answered again by a build served from the store.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use codec::json::J;
use common::{one_tool_table, scratch, script, unit};
use toolkit::{Env, Toolkit};

/// Oracle: the script writes two known lines and an empty one to the error stream and succeeds; the report states those two lines.
#[test]
fn a_build_answers_the_warning_text_its_compiler_wrote_and_a_repeat_answers_the_same_text() {
    let dir = scratch("complaint_text");
    script(
        &dir.join("fakecc"),
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'fakecc 1.0'; exit 0; fi\n\
         out=\"\"; prev=\"\"\nfor a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\n\
         echo 'u.c:1:5: warning: unused variable' >&2\necho >&2\necho 'u.c:1:5: note: declared here' >&2\n\
         echo built > \"$out\"\n",
    );
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    let tk = Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env)
        .unwrap()
        .with_library("the library under test");
    let store = dir.join("store");
    let first = common::member(&tk.build(&unit("u", "int x;"), &store).unwrap(), "report");
    let text = "u.c:1:5: warning: unused variable\nu.c:1:5: note: declared here";
    assert_eq!(first.get("complaint").and_then(J::str), Some(text));
    assert_eq!(first.get("complaint_lines").map(J::int), Some(2));
    let again = tk.build(&unit("u", "int x;"), &store).unwrap();
    assert_eq!(common::member(&again, "hit"), J::Bool(true));
    assert_eq!(
        common::member(&again, "report")
            .get("complaint")
            .and_then(J::str),
        Some(text)
    );
}

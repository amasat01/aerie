//! What a tool's failure and a request's names say: a crash is a crash, whatever caps are configured, and a name that would leave
//! the folder of its request is refused at the door.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{one_tool_table, scratch, script, unit};
use toolkit::{Env, Kind, Toolkit};

/// A toolkit whose compiler is the script `body` in `dir`.
fn toolkit_running(dir: &std::path::Path, body: &str) -> Toolkit {
    script(&dir.join("fakecc"), body);
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env)
        .unwrap()
        .with_library("the library under test")
}

/// Oracle: the shell's `kill -SEGV $$` ends the compiler with signal 11, as a crash of a real compiler does; the table's default
/// address cap is configured, and a crash is not the cap.
#[test]
fn a_compiler_that_crashes_is_reported_as_the_signal_that_ended_it_and_not_as_the_cap() {
    let dir = scratch("crash");
    let tk = toolkit_running(
        &dir,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'fakecc 1.0'; exit 0; fi\nkill -SEGV $$\n",
    );
    let refused = tk
        .build(&unit("u", "int x;"), &dir.join("store"))
        .unwrap_err();
    assert_eq!(refused.kind, Kind::ToolFailed, "{}", refused.message);
    assert!(refused.message.contains("signal 11"), "{}", refused.message);
    assert!(
        !refused.message.contains("address-space cap"),
        "{}",
        refused.message
    );
}

/// Oracle: a name is one path component; each of these would write outside the scratch folder of the request.
#[test]
fn a_name_or_suffix_that_leaves_the_request_folder_is_refused_by_name() {
    let dir = scratch("names");
    let tk = toolkit_running(&dir, "#!/bin/sh\necho 'fakecc 1.0'\n");
    let store = dir.join("store");
    for name in ["../escape", "a/b", ".hidden", "a..b", ""] {
        let why = tk.build(&unit(name, "int x;"), &store).unwrap_err();
        assert_eq!(why.kind, Kind::BadRequest, "{name}: {}", why.message);
        assert!(why.message.contains("name"), "{name}: {}", why.message);
    }
    let request = unit("u", "int x;").replace("\"u\"", "\"u\",\"output_suffix\":\"/../x\"");
    let why = tk.build(&request, &store).unwrap_err();
    assert!(why.message.contains("output_suffix"), "{}", why.message);
}

//! Helpers the test files share.

/// Says that the running test checked nothing: one line `skipped: <test>: <reason>`, which ends with `[<variable>]` when the
/// reason is a variable of the environment the test reads, so the gate can tell a skip it must accept (the variable is unset)
/// from one it must refuse (the variable is set and the test was still skipped). The test's name is its thread's name.
pub fn skipped(variable: Option<&str>, reason: &str) {
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    match variable {
        Some(name) => println!("skipped: {test}: {reason} [{name}]"),
        None => println!("skipped: {test}: {reason}"),
    }
}

/// The plain-C library's machine answer for this machine, as text; none when it has no C compiler.
#[allow(
    dead_code,
    reason = "only the files that build with the plain-C library use it"
)]
pub fn c_machine(root: &std::path::Path) -> Option<String> {
    use codec::json::{self, J};
    let ask = format!(
        r#"{{"target": "embedded-c", "options": {{}}, "opt_level": "O1", "root": "{}"}}"#,
        root.display()
    );
    let answer = aerie_lowering::tool::machine(&aerie_embedded_c_lib::CBackend, &ask).unwrap();
    match json::parse(&answer).unwrap().get("tools_absent") {
        Some(J::Str(_)) => None,
        _ => Some(answer),
    }
}

//! The raise entry of the cpu library: the kernels of the example project are raised through the entry table with the library's own
//! compiler, trace headers and recording archive, and their IR digests are the ones the command-line tool gives for the same request.
//! Needs `CXX` (the compiler the tool is run with) and the built tool, as `tests/raise/run.sh` of the aether checkout builds it.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use aerie_replay::Target;
use codec::json::{self, J};
use raptor_ir::canon::{rx_canonical, rx_digest};
use raptor_ir::door::RX_OK;
use raptor_ir::dump::rx_load;
use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The aether checkout beside the library tree.
fn aether() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../aether")
}

/// A fresh empty working folder for one test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aerie_raise_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A path of the example project.
fn project(path: &str) -> String {
    aether()
        .join("tests/raise/project")
        .join(path)
        .display()
        .to_string()
}

/// The raise entry's answer, or the refusal text and its code.
fn raise(request: &str) -> Result<String, (String, String)> {
    let table = aerie_replay::table_of(Target::Host);
    // SAFETY: the request is valid for its length and the reply is the one `ask` prepares.
    let answered = aerie_replay::ask(table, |reply| unsafe {
        (table.raise)(request.as_ptr().cast(), request.len(), reply)
    });
    if answered.status == RX_OK {
        Ok(answered.text)
    } else {
        Err((answered.text, answered.code))
    }
}

/// The canonical digest of an IR document, read in a context of the library as a front end reads it.
fn digest(ir: &str) -> String {
    let table = aerie_replay::table_of(Target::Host);
    // SAFETY: the table's context maker takes nothing.
    let ctx = unsafe { (table.ctx_new)() };
    let (mut roots, mut count) = ([0u32; 64], 0usize);
    let mut walk = 0u32;
    let mut out = [0 as c_char; 65];
    // SAFETY: every pointer is valid for the length given beside it, and `ctx` is live until freed below.
    unsafe {
        let said = || {
            CStr::from_ptr((table.last_error)(ctx))
                .to_str()
                .unwrap()
                .to_string()
        };
        let loaded = rx_load(
            ctx.cast(),
            ir.as_ptr().cast(),
            ir.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &raw mut count,
        );
        assert_eq!(loaded, RX_OK, "load: {}", said());
        let walked = rx_canonical(
            ctx.cast(),
            roots.as_ptr(),
            count,
            // a declaration states the kernel's index width; these kernels state none, so it is 32 bits
            c"(IndexWidth(bits=32),)".as_ptr(),
            std::ptr::null(),
            c"()".as_ptr(),
            &raw mut walk,
        );
        assert_eq!(walked, RX_OK, "canonical: {}", said());
        assert_eq!(
            rx_digest(ctx.cast(), walk, out.as_mut_ptr()),
            RX_OK,
            "digest: {}",
            said()
        );
        let text = CStr::from_ptr(out.as_ptr()).to_str().unwrap().to_string();
        (table.ctx_free)(ctx);
        text
    }
}

/// The request of the example project's four kernels, in the author's terms only.
fn request(out: &Path) -> String {
    format!(
        r#"{{"entry": "{}", "kernels": ["physics::drag", "physics::relax", "physics::band", "physics::gear"],
            "roots": ["{}", "{}"], "include": ["{}", "{}"], "out": "{}"}}"#,
        project("physics/kernels.cpp"),
        project("physics"),
        project("numerics"),
        project("physics/include"),
        project("numerics/include"),
        out.display()
    )
}

/// The kernels of an answer: name, IR and plane report.
fn kernels(answer: &str) -> Vec<(String, String, String)> {
    let parsed = json::parse(answer).unwrap();
    parsed
        .get("kernels")
        .unwrap()
        .arr()
        .iter()
        .map(|k| {
            let text = |key: &str| k.get(key).and_then(J::str).unwrap().to_string();
            (text("name"), text("ir"), text("planes"))
        })
        .collect()
}

/// The command-line tool, built here with the cargo that runs this test, so that the test relies on no earlier step.
fn command_line_tool() -> PathBuf {
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let built = Command::new(cargo)
        .args(["build", "--release", "--manifest-path"])
        .arg(aether().join("rs/raise/Cargo.toml"))
        .status()
        .unwrap();
    assert!(built.success(), "the raise tool does not build");
    aether().join("rs/raise/target/release/raise")
}

/// Oracle: the command-line tool, run on the same request with the compiler of `CXX`, the aether checkout and the raptor checkout; the
/// digest of the IR it writes for each kernel is the digest the entry's answer must have, and the plane reports are the files'.
#[test]
fn the_kernels_of_the_example_project_have_the_digests_the_command_line_tool_gives() {
    let tool = command_line_tool();
    let reference = scratch("reference");
    let ran = Command::new(&tool)
        .args(["--entry", &project("physics/kernels.cpp")])
        .args([
            "--kernel",
            "physics::drag",
            "physics::relax",
            "physics::band",
            "physics::gear",
        ])
        .args(["--root", &project("physics"), &project("numerics")])
        .arg("-I")
        .arg(project("physics/include"))
        .arg("-I")
        .arg(project("numerics/include"))
        .arg("--cxx")
        .arg(std::env::var("CXX").expect("set CXX to the compiler the tool is run with"))
        .arg("--trace-include")
        .arg(aether())
        .arg("--ir")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../raptor"))
        .arg("--out")
        .arg(&reference)
        .output()
        .unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    let answered = kernels(&raise(&request(&scratch("entry"))).unwrap());
    assert_eq!(answered.len(), 4);
    for (name, ir, planes) in answered {
        let file = |ext: &str| {
            std::fs::read_to_string(reference.join(format!("{}.{ext}", name.replace("::", "_"))))
                .unwrap()
        };
        assert_eq!(digest(&ir), digest(&file("ir")), "{name}");
        assert_eq!(planes, file("planes"), "{name}");
    }
}

/// Oracle: the members of the author's build the request states; a compiler is not one of them.
#[test]
fn a_request_that_names_a_compiler_is_refused_by_name() {
    let out = scratch("compiler");
    let request = format!(r#"{{"cxx": "/usr/bin/c++", "out": "{}"}}"#, out.display());
    let (why, code) = raise(&request).unwrap_err();
    assert!(why.contains(r#"the member "cxx" is not one of"#), "{why}");
    assert_eq!(code, "bad_request");
}

/// Oracle: the raise crate's refusal of a response file that states what the library supplies, naming the file and the flag.
#[test]
fn a_response_file_that_names_a_compiler_is_refused_naming_the_file_and_the_flag() {
    let out = scratch("response");
    let file = out.join("request.rsp");
    std::fs::write(&file, "--cxx\n/usr/bin/c++\n").unwrap();
    let request = format!(
        r#"{{"response_files": ["{}"], "out": "{}"}}"#,
        file.display(),
        out.display()
    );
    let (why, code) = raise(&request).unwrap_err();
    assert!(
        why.contains(&format!(
            "response file {}: --cxx is supplied by the library",
            file.display()
        )),
        "{why}"
    );
    assert_eq!(code, "bad_request");
}

/// Oracle: the driver's refusal of a kernel it cannot find, which names the kernel `--out`: the name was taken as a kernel, not as
/// the flag of the output folder.
#[test]
fn a_kernel_named_out_raises_as_a_kernel() {
    let request = request(&scratch("named_out")).replace("physics::gear", "--out");
    let (why, code) = raise(&request).unwrap_err();
    assert!(why.contains("kernel --out is not defined"), "{why}");
    assert_eq!(code, "tool_failed");
}

/// Oracle: the refusal names the library asked and the library that raises.
#[test]
fn the_cuda_library_refuses_a_raise_naming_the_library_that_raises() {
    let table = aerie_replay::table_of(Target::Device);
    let request = request(&scratch("device"));
    // SAFETY: the request is valid for its length and the reply is the one `ask` prepares.
    let answered = aerie_replay::ask(table, |reply| unsafe {
        (table.raise)(request.as_ptr().cast(), request.len(), reply)
    });
    assert_ne!(answered.status, RX_OK);
    assert!(
        answered
            .text
            .contains("the library cuda does not raise C++ kernels: the cpu library raises them"),
        "{}",
        answered.text
    );
    assert_eq!(answered.code, "bad_request");
}

/// Oracle: the driver's own refusal, naming the kernel.
#[test]
fn a_kernel_that_is_not_defined_is_refused_by_name() {
    let request = request(&scratch("missing")).replace("physics::gear", "physics::nosuch");
    let (why, code) = raise(&request).unwrap_err();
    assert!(why.contains("physics::nosuch"), "{why}");
    assert_eq!(code, "tool_failed");
}

/// Oracle: the negative header's own line, 9, where the loop is written.
#[test]
fn an_unbounded_while_on_a_traced_value_is_refused_naming_its_line() {
    let request = format!(
        r#"{{"entry": "{}", "kernels": ["bad::unbounded"], "roots": ["{}"], "out": "{}"}}"#,
        project("negative/bad.h"),
        project("negative"),
        scratch("unbounded").display()
    );
    let (why, code) = raise(&request).unwrap_err();
    assert!(why.contains("bad.h:9"), "{why}");
    assert_eq!(code, "tool_failed");
}

/// The author entry over the roots of an IR document: the text, or the refusal text.
fn author(ir: &str, name: &str) -> Result<String, String> {
    let table = aerie_replay::table_of(Target::Host);
    // SAFETY: the table's context maker takes nothing.
    let ctx = unsafe { (table.ctx_new)() };
    let (mut roots, mut count) = ([0u32; 64], 0usize);
    let name = CString::new(name).unwrap();
    // SAFETY: every pointer is valid for the length given beside it, and `ctx` is live until freed below.
    let answered = unsafe {
        let loaded = rx_load(
            ctx.cast(),
            ir.as_ptr().cast(),
            ir.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &raw mut count,
        );
        assert_eq!(loaded, RX_OK, "load");
        aerie_replay::ask(table, |reply| {
            (table.author)(
                ctx,
                roots.as_ptr(),
                count,
                name.as_ptr(),
                c"[]".as_ptr(),
                2,
                reply,
            )
        })
    };
    // SAFETY: `ctx` came from this table's `ctx_new` and is freed once.
    unsafe { (table.ctx_free)(ctx) };
    if answered.status == RX_OK {
        Ok(answered.text)
    } else {
        Err(answered.text)
    }
}

/// Oracle: the digest of the kernel the raise gave. The text the entry writes for a kernel is raised again, from a header that holds
/// it, and has the digest of the original.
#[test]
fn the_text_written_for_a_raised_kernel_raises_again_to_its_digest() {
    let answered = kernels(&raise(&request(&scratch("author"))).unwrap());
    let (name, ir, _) = answered.into_iter().next().unwrap();
    let function = name.replace("::", "_");
    let text = author(&ir, &function).unwrap();
    assert!(text.contains(&format!("inline void {function}(")), "{text}");
    let folder = scratch("author_again");
    std::fs::write(folder.join("written.h"), &text).unwrap();
    std::fs::write(folder.join("entry.cpp"), "#include \"written.h\"\n").unwrap();
    let again = format!(
        r#"{{"entry": "{0}", "kernels": ["{function}"], "roots": ["{1}"], "include": ["{1}"], "out": "{1}"}}"#,
        folder.join("entry.cpp").display(),
        folder.display()
    );
    let [(_, ir_again, _)] = <[_; 1]>::try_from(kernels(&raise(&again).unwrap())).unwrap();
    assert_eq!(digest(&ir_again), digest(&ir));
}

/// Oracle: the refusal names the kernel, and the call writes no text.
#[test]
fn a_barrier_outside_a_group_is_refused_by_name_with_no_text() {
    let ir = "raptor.ir.dump/2\nn|Barrier|bool|()|None|()|()\nroot|#0\n";
    let why = author(ir, "stray").unwrap_err();
    assert!(why.starts_with("kernel stray"), "{why}");
}

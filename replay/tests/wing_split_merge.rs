//! Leg 4 of the isolation proof: the merge across separately built libraries. Every call of the fixture
//! (`tests/data/typed_calls.jsonl`) is lowered by the cpu library and by the cuda library as they ship: two loadable objects built
//! apart, each holding its own copy of the lowering and one writer wing, loaded side by side and asked through the entry table
//! each exports. The device library leads; the host library lowers beside it to the record the device answer states, with each
//! library's writer record taken from the other's `writer` entry; the cpu library's `merge` joins the two answers.
//!
//! Oracle: the same build inside this test binary, where both libraries share one lowering (`typed::run`, `lower::merge`). The
//! merged answer of the loaded libraries equals it for every call, so nothing the build needs travels through state the two
//! libraries would share only when linked into one program. Not vacuous: every call must lower and merge (a refusal fails the
//! test), the fixture must hold its calls, each library must be the loadable object built by this run, found by its path, and the
//! two paths and the two entry tables must differ.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::aerie_h::ObTable;
use aerie_lowering::lower::request::KernelRequest;
use aerie_replay::Target;
use raptor_ir::door::RX_OK;
use std::ffi::{c_void, CString};
use std::path::PathBuf;
use std::process::Command;

extern "C" {
    fn dlopen(path: *const std::ffi::c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

/// `RTLD_NOW | RTLD_LOCAL`: each library keeps its own symbols, as the loader opens it.
const NOW_LOCAL: i32 = 2;

/// The loadable objects of the cpu and the cuda library, built by this test with the cargo that runs it and the profile its own
/// code was compiled with (`dev` with debug assertions, else `release`), found where cargo says it wrote them (the
/// `compiler-artifact` messages), so that the test relies on no earlier step, on no folder layout and never on a library of
/// another build.
fn built_libraries() -> [PathBuf; 2] {
    let profile = if cfg!(debug_assertions) {
        "dev"
    } else {
        "release"
    };
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml");
    let built = Command::new(cargo)
        .args([
            "build",
            "--message-format=json",
            "--profile",
            profile,
            "-p",
            "aerie_cpu_door",
            "-p",
            "aerie_cuda_door",
        ])
        .arg("--manifest-path")
        .arg(&manifest)
        .stderr(std::process::Stdio::inherit())
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "the two loadable libraries do not build"
    );
    let messages = String::from_utf8(built.stdout).unwrap();
    ["aerie_cpu", "aerie_cuda"].map(|name| {
        let mut found = vec![];
        for line in messages.lines() {
            let message = codec::json::parse(line).unwrap();
            let target = message.get("target");
            let kinds = target.map_or_else(Default::default, |t| {
                t.get("kind")
                    .map_or_else(Default::default, codec::json::J::strs)
            });
            if message.get("reason").and_then(codec::json::J::str) == Some("compiler-artifact")
                && target
                    .and_then(|t| t.get("name"))
                    .and_then(codec::json::J::str)
                    == Some(name)
                && kinds.iter().any(|kind| kind == "cdylib")
            {
                let files = message
                    .get("filenames")
                    .map_or_else(Default::default, codec::json::J::strs);
                found.extend(files.into_iter().filter(|file| {
                    std::path::Path::new(file)
                        .extension()
                        .is_some_and(|ext| ext == "dylib" || ext == "so")
                }));
            }
        }
        match found.as_slice() {
            [path] => PathBuf::from(path),
            other => panic!(
                "cargo states {} loadable objects of {name}: {other:?}",
                other.len()
            ),
        }
    })
}

/// The entry table the loadable object at `path` exports.
fn table_of(path: &std::path::Path) -> &'static ObTable {
    let path = CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: the object exports `aerie_v1`, which answers its static table; the handle is never closed.
    unsafe {
        let handle = dlopen(path.as_ptr(), NOW_LOCAL);
        assert!(!handle.is_null(), "{path:?} does not load");
        let entry = dlsym(handle, c"aerie_v1".as_ptr());
        assert!(!entry.is_null(), "{path:?} exports no aerie_v1");
        let aerie_v1: extern "C" fn() -> *const ObTable = std::mem::transmute(entry);
        &*aerie_v1()
    }
}

/// The answer of the library of `table` to `request` over the nodes of the call's dump, loaded in a context of that library.
fn lowered(table: &ObTable, call: &typed::Call, request: &KernelRequest) -> String {
    // SAFETY: the context comes from the table and is freed by it; the dump, the request and the handle buffer outlive the calls.
    unsafe {
        let ctx = (table.ctx_new)();
        assert!(!ctx.is_null(), "{}: no context", call.name);
        let (mut handles, mut n) = (vec![0u32; 4096], 0usize);
        let loaded = (table.load)(
            ctx,
            call.dump.as_ptr().cast(),
            call.dump.len(),
            handles.as_mut_ptr(),
            handles.len(),
            &raw mut n,
        );
        assert_eq!(loaded, RX_OK, "{}: the dump loads", call.name);
        let text = request.to_json();
        let answered = aerie_replay::ask(table, |reply| {
            (table.lower)(ctx, text.as_ptr().cast(), text.len(), reply)
        });
        (table.ctx_free)(ctx);
        assert_eq!(answered.status, RX_OK, "{}: {}", call.name, answered.text);
        answered.text
    }
}

/// The device answer of a build of two libraries and the host answer lowered beside it: the device library leads.
fn both(
    call: &typed::Call,
    device: impl Fn(&KernelRequest) -> String,
    host: impl Fn(&KernelRequest) -> String,
) -> [String; 2] {
    let lead = typed::request_for(call, Target::Device, false);
    let lead_text = device(&lead);
    let beside = typed::request_for(call, Target::Host, false);
    [lead_text, host(&beside)]
}

#[test]
fn every_call_merges_the_same_across_separately_built_libraries_as_in_one_program() {
    let [cpu_path, cuda_path] = built_libraries();
    let (cpu, cuda) = (table_of(&cpu_path), table_of(&cuda_path));
    // two objects, loaded apart: one object loaded twice would answer one table and prove nothing about the split
    assert_ne!(cpu_path, cuda_path, "the two libraries are one file");
    assert!(
        !std::ptr::eq(cpu, cuda),
        "the two libraries answer one entry table"
    );
    let calls = typed::calls();
    assert!(
        calls.len() >= 25,
        "the fixture shrank to {} calls",
        calls.len()
    );
    let order = ["cuda", "host"];
    for machine in typed::MACHINES {
        typed::on(machine, || merged_alike(cpu, cuda, &calls, &order));
    }
}

/// Every call of `calls` merged across the two loaded libraries equals the merge in one program, for the machine stated now.
fn merged_alike(cpu: &ObTable, cuda: &ObTable, calls: &[typed::Call], order: &[&str; 2]) {
    for call in calls {
        let apart = both(call, |r| lowered(cuda, call, r), |r| lowered(cpu, call, r));
        let input = merge_input::input(order, &[&apart[0], &apart[1]]);
        // SAFETY: the input is valid for its length and the reply is the one `ask` prepares.
        let merged = aerie_replay::ask(cpu, |reply| unsafe {
            (cpu.merge)(input.as_ptr().cast(), input.len(), reply)
        });
        assert_eq!(
            merged.status, RX_OK,
            "{}: merge: {}",
            call.name, merged.text
        );
        let run = |r: &KernelRequest| {
            typed::run(call, r)
                .unwrap_or_else(|why| panic!("{}: {why}", call.name))
                .to_json()
        };
        let together = both(call, run, run);
        let reference =
            aerie_lowering::lower::merge(&merge_input::input(order, &[&together[0], &together[1]]))
                .unwrap_or_else(|why| {
                    panic!("{}: merge in one program: {}", call.name, why.reason)
                });
        assert_eq!(
            merged.text, reference,
            "{}: the merge across the two loaded libraries differs",
            call.name
        );
    }
}

//! Kernels as the front end asks the lowering for them (`tests/data/typed_calls.jsonl`), lowered by the compiled libraries as the
//! door does: the nodes of the call's dump loaded into a fresh context, the request's facts answered by the target's library for a
//! machine of the test's own, and the lowering run on both.
#![allow(dead_code, reason = "each test file uses some of these")]
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest};
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};
use raptor_ir::dump::rx_load;

/// The device compiler identity the device facts are asked with.
const DEVICE_COMPILER: &str =
    "/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0";
/// The host compiler identity the host facts are asked with.
const HOST_COMPILER: &str = "/usr/bin/c++ || Apple clang version 21.0.0 || 0";

/// One line of the fixture: a kernel's typed request and the text of the nodes it names.
pub struct Call {
    /// The name of the line, which says the kernel and the target it is lowered for.
    pub name: String,
    /// The request as the front end states it, without a machine.
    request: Json,
    /// The dump text of the nodes the request's sinks name.
    pub dump: String,
}

/// A call of the name `name` whose request is the object `request` and whose nodes are the dump text `dump`: a kernel the fixture file
/// does not hold, stated as a front end would state it.
#[allow(
    dead_code,
    reason = "only the file that builds chains of its own uses it"
)]
pub fn stated(name: &str, request: Json, dump: String) -> Call {
    Call {
        name: name.into(),
        request,
        dump,
    }
}

/// The call with its plane `from` named `to` in the request and in the nodes, as a front end that names it so would state it.
pub fn renamed(call: &Call, from: &str, to: &str) -> Call {
    let request = Contract::parse(
        &call
            .request
            .to_text()
            .replace(&format!("\"{from}\""), &format!("\"{to}\"")),
    )
    .expect("the renamed request reads")
    .0;
    Call {
        name: call.name.clone(),
        request,
        dump: call
            .dump
            .replace(&format!("('name', '{from}')"), &format!("('name', '{to}')")),
    }
}

/// The call with the integer dtype `from` stated as `to` in the request's slots and in the nodes (their dtype and the dtype a cast
/// names), as a front end that types the same kernel so would state it.
#[allow(
    dead_code,
    reason = "only the file that lowers a kernel at another index width uses it"
)]
pub fn retyped(call: &Call, from: &str, to: &str) -> Call {
    let word = |name: &str| name[..1].to_ascii_uppercase() + &name[1..];
    let request = Contract::parse(
        &call
            .request
            .to_text()
            .replace(&format!("\"{}\"", word(from)), &format!("\"{}\"", word(to))),
    )
    .expect("the retyped request reads")
    .0;
    Call {
        name: call.name.clone(),
        request,
        dump: call
            .dump
            .replace(&format!("|{from}|"), &format!("|{to}|"))
            .replace(
                &format!("('literal', '{from}')"),
                &format!("('literal', '{to}')"),
            ),
    }
}

/// Every line of the fixture, in file order.
pub fn calls() -> Vec<Call> {
    calls_of("typed_calls.jsonl")
}

/// The call of the values-only eigen solve of 32 rows, which the device splits into stages only for a device whose architecture it
/// knows (see [`run_on`]); it is a file of its own so that the calls every file sweeps stay the same.
#[allow(dead_code, reason = "only the files that lower the eigen solve use it")]
pub fn eigh_values_32() -> Call {
    calls_of("eigh_values_32_call.jsonl")
        .pop()
        .expect("a line of the file")
}

/// The lines of a kernel that finishes samples and of a segmented one, lowered by a device whose card is known: each states a count
/// or a mark only the device's own text gives.
pub fn finishing_calls() -> Vec<Call> {
    calls_of("finish_calls.jsonl")
}

/// Every line of the file `name` of the fixture folder, in file order.
fn calls_of(name: &str) -> Vec<Call> {
    let text = std::fs::read_to_string(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR")))
        .expect("the fixture");
    let part = |line: &Json, key: &str| line.get(key).expect("a member of the line").clone();
    text.lines()
        .map(|line| {
            let line = Contract::parse(line).expect("a line of JSON").0;
            Call {
                name: part(&line, "name").str().expect("a name").into(),
                request: part(&line, "request"),
                dump: part(&line, "dump").str().expect("a dump").into(),
            }
        })
        .collect()
}

/// The host machine a fixture states: the instruction set and the widest vector set its texts are written for.
#[derive(Clone, Copy)]
pub struct Machine {
    /// The instruction set, as the host's stated machine names it.
    pub isa: &'static str,
    /// The vector instruction set.
    pub vector_isa: &'static str,
}

/// The machine every file states unless it runs a body [`on`] another.
pub const NEON: Machine = Machine {
    isa: "arm64",
    vector_isa: "neon",
};

/// The machines a file that must not depend on the machine it runs on states in turn: the default and two x86 vector sets.
pub const MACHINES: [Machine; 3] = [
    NEON,
    Machine {
        isa: "x86_64",
        vector_isa: "avx2",
    },
    Machine {
        isa: "x86_64",
        vector_isa: "avx512",
    },
];

thread_local! {
    /// The machine this thread's requests and facts state.
    static STATED: std::cell::Cell<Machine> = const { std::cell::Cell::new(NEON) };
}

/// Runs `body` with every request and facts answer of this thread stating `machine`.
pub fn on<T>(machine: Machine, body: impl FnOnce() -> T) -> T {
    let before = STATED.replace(machine);
    let out = body();
    STATED.set(before);
    out
}

/// The facts the library of `target` answers for the test's machine.
fn facts_of(target: Target) -> String {
    facts_stating(target, None)
}

/// The caches and the instruction set of the test's host as its machine answer states them.
fn host_record() -> Vec<(String, Json)> {
    vec![
        ("l1d_cache_bytes".to_string(), Json::Num("32768".into())),
        ("l2_cache_bytes".to_string(), Json::Num("1048576".into())),
        ("cache_source".to_string(), Json::Str("stated".into())),
        // the instruction set the loaded libraries are told, the one the facts of the same machine state
        ("arch".to_string(), Json::Str(STATED.get().isa.into())),
        (
            "vector_isa".to_string(),
            Json::Str(STATED.get().vector_isa.into()),
        ),
    ]
}

/// The facts the library of `target` answers for the test's machine, whose device states the architecture `arch`.
fn facts_stating(target: Target, arch: Option<&str>) -> String {
    let (name, compiler, mut stated) = match target {
        Target::Host => (
            "host",
            HOST_COMPILER,
            // the fake host compiler is clang: its predefined macros state no GCC
            vec![
                ("headers".to_string(), Json::Str("roots".into())),
                ("gcc".to_string(), Json::Bool(false)),
                ("l1d_bytes".to_string(), Json::Num("32768".into())),
                ("l2_bytes".to_string(), Json::Num("1048576".into())),
                ("cache_source".to_string(), Json::Str("stated".into())),
                // the instruction set is stated, not probed: the sizes a host text checks its rows against follow the vector set,
                // so a replay of the recorded texts is the same on every machine that runs it
                ("isa".to_string(), Json::Str(STATED.get().isa.into())),
                (
                    "vector_isa".to_string(),
                    Json::Str(STATED.get().vector_isa.into()),
                ),
            ],
        ),
        Target::Device => (
            "cuda",
            DEVICE_COMPILER,
            vec![("device_release".to_string(), Json::Str("12.6".into()))],
        ),
    };
    if let (Target::Device, Some(arch)) = (target, arch) {
        stated.push(("device_arch".to_string(), Json::Str(arch.into())));
    }
    aerie_replay::answer_named(
        name,
        compiler,
        &aerie_cpu_lib::host_state::probe(),
        &Json::Obj(stated).to_text(),
    )
    .unwrap_or_else(|why| panic!("{name} facts: {why:?}"))
}

/// The kind of library that serves a target id: the device library serves `cuda`, the host library every other id (and refuses it).
fn served_by(id: &str) -> Target {
    match id {
        "cuda" => Target::Device,
        _ => Target::Host,
    }
}

/// The id of the target a library of `target`'s kind serves.
fn id_of(target: Target) -> &'static str {
    match target {
        Target::Host => "host",
        Target::Device => "cuda",
    }
}

/// The target the call's request asks for.
fn target_of(call: &Call) -> Target {
    match call.request.get("target").and_then(Json::str) {
        Some(id @ ("host" | "cuda")) => served_by(id),
        other => panic!("{}: the request asks for {other:?}", call.name),
    }
}

/// The members of the call's request for `target`: the request as the front end states it, with the id of its one target and the
/// machine answer the door keeps, which the merge hands on into the build asks (nothing here builds).
fn members_of(call: &Call, target: Target) -> Vec<(String, Json)> {
    let Json::Obj(mut members) = call.request.clone() else {
        panic!("{}: the request is an object", call.name);
    };
    members.retain(|(name, _)| name != "target");
    members.push(("target".into(), Json::Str(id_of(target).into())));
    // the host's caches are stated in the machine answer, as a machine that states its own caches states them, so the host text's
    // tile rule is the same on every machine
    let stated = match target {
        Target::Host => vec![("host".to_string(), Json::Obj(host_record()))],
        Target::Device => vec![],
    };
    members.push((
        "machine".into(),
        Json::Obj(vec![
            ("key".into(), Json::Str(format!("replay-{}", id_of(target)))),
            ("stated".into(), Json::Obj(stated)),
            ("tools_absent".into(), Json::Null),
        ]),
    ));
    members
}

/// The writer record the library that serves the target `id` states in its facts answer for the test's machine: what the plan hands a request
/// for each other library of its build.
#[allow(
    dead_code,
    reason = "only the files that lower a build of two libraries use it"
)]
pub fn writer_of(id: &str) -> Json {
    let target = served_by(id);
    let facts = facts_of(target);
    let parsed = aether_contract::json::Contract::parse(&facts).expect("a facts answer");
    parsed
        .0
        .get("writer")
        .cloned()
        .expect("the facts answer states its writer")
}

/// The request of the call for `target`. `exports_block` asks for the self-check block in the unit texts, as a text compiled alone
/// does.
pub fn request_for(call: &Call, target: Target, exports_block: bool) -> KernelRequest {
    let members = members_of(call, target);
    let mut request =
        KernelRequest::from_json(&Json::Obj(members).to_text()).expect("the request reads");
    // the door takes the image format of a device build from the machine the front end states
    request.image_format = (target == Target::Device).then(|| "Cubin".to_string());
    request.exports_block = exports_block;
    request
}

/// A change to the members of a request.
#[allow(
    dead_code,
    reason = "only the file that sweeps malformed requests uses it"
)]
pub type Mutation<'a> = &'a dyn Fn(&mut Vec<(String, Json)>);

/// What the host library answers to the call's request after `mutate` has changed its members (a malformed request), or the reason
/// of the refusal, which is the request reader's or the lowering's.
#[allow(
    dead_code,
    reason = "only the file that sweeps malformed requests uses it"
)]
pub fn lowered_after(call: &Call, mutate: Mutation) -> Result<KernelAnswer, String> {
    let mut members = members_of(call, Target::Host);
    mutate(&mut members);
    let request =
        KernelRequest::from_json(&Json::Obj(members).to_text()).map_err(|why| why.reason)?;
    run(call, &request)
}

/// What the library of the request's one target answers to `request` over the nodes of the call's dump, or its refusal's reason:
/// the facts answer is derived as the door derives it from the machine, here the library's answer for the test's machine .
pub fn run(call: &Call, request: &KernelRequest) -> Result<KernelAnswer, String> {
    run_on(call, request, None)
}

/// [`run`] for a machine whose device states the architecture `arch`.
pub fn run_on(
    call: &Call,
    request: &KernelRequest,
    arch: Option<&str>,
) -> Result<KernelAnswer, String> {
    // a request for an id no library here serves is lowered by the host library, which must refuse it
    let target = served_by(&request.target);
    let own_facts = facts_stating(target, arch);
    let ctx = loaded(call);
    let text = request.to_json();
    let done = match target {
        Target::Host => aerie_lowering::lower::lower(&aerie_cpu_lib::Cpu, ctx, &text, &own_facts),
        Target::Device => {
            aerie_lowering::lower::lower(&aerie_cuda_lib::Cuda, ctx, &text, &own_facts)
        }
    };
    // SAFETY: `ctx` is not used again.
    unsafe { rx_ctx_free(ctx) };
    done.map_err(|why| why.reason)
}

/// What `library` answers to the request over the nodes of the call's dump, as the library of the target the request names would, when
/// its data documents are not the shipped ones: the facts are the shipped library's own for the test's machine.
#[allow(
    dead_code,
    reason = "only the file that lowers with a card of its own uses it"
)]
pub fn run_by<B: aerie_lowering::backend::Backend>(
    call: &Call,
    request: &KernelRequest,
    library: &B,
    arch: Option<&str>,
) -> Result<KernelAnswer, String> {
    let facts = facts_stating(served_by(&request.target), arch);
    let ctx = loaded(call);
    let done = aerie_lowering::lower::lower(library, ctx, &request.to_json(), &facts);
    // SAFETY: `ctx` is not used again.
    unsafe { rx_ctx_free(ctx) };
    done.map_err(|why| why.reason)
}

/// What the embedded-c library answers to the call, asked for the machine answer `machine` that library gave: the request of the
/// call for the host with its target and machine replaced, the facts derived from the machine as the door derives them.
pub fn run_embedded(call: &Call, machine: &Json) -> Result<KernelAnswer, String> {
    let Json::Obj(mut members) = Contract::parse(&request_for(call, Target::Host, false).to_json())
        .expect("the request text")
        .0
    else {
        panic!("{}: the request is an object", call.name);
    };
    members.retain(|(name, _)| name != "target" && name != "machine");
    members.push(("target".into(), Json::Str("embedded-c".into())));
    members.push(("machine".into(), machine.clone()));
    let facts = aerie_lowering::tool::facts_for(&aerie_embedded_c_lib::CBackend, machine)
        .unwrap_or_else(|why| panic!("embedded-c facts: {why:?}"));
    let ctx = loaded(call);
    let done = aerie_lowering::lower::lower(
        &aerie_embedded_c_lib::CBackend,
        ctx,
        &Json::Obj(members).to_text(),
        &facts,
    );
    // SAFETY: `ctx` is not used again.
    unsafe { rx_ctx_free(ctx) };
    done.map_err(|why| why.reason)
}

/// A fresh context holding the nodes of the call's dump.
fn loaded(call: &Call) -> *mut raptor_ir::Ctx {
    let ctx = rx_ctx_new();
    // SAFETY: `ctx` is the live context just made; the dump and the handle buffer outlive the calls.
    let loaded = unsafe {
        assert_eq!(raptor_wings::declare::rw_declare_kinds(ctx), RX_OK);
        let (mut handles, mut n) = (vec![0u32; 4096], 0usize);
        rx_load(
            ctx,
            call.dump.as_ptr().cast(),
            call.dump.len(),
            handles.as_mut_ptr(),
            handles.len(),
            &raw mut n,
        )
    };
    assert_eq!(loaded, RX_OK, "{}: the dump loads", call.name);
    ctx
}

/// The answer of the library of the call's target to the call. `exports_block` asks for the self-check block in the unit texts, as a text compiled alone does.
///
/// # Panics
/// Panics with the library's refusal when it refuses the call.
pub fn lowered(call: &Call, exports_block: bool) -> KernelAnswer {
    let request = request_for(call, target_of(call), exports_block);
    run(call, &request).unwrap_or_else(|why| panic!("{}: {}", call.name, why))
}

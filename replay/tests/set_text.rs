//! The set text: one C++ text for the units of one or several answers built into one library. The answers come from the kernels of
//! `tests/data/typed_calls.jsonl`, lowered once asking for the texts of a single kernel (the exports block in the first text) and
//! once for the texts of a set (no block anywhere). The compile and link legs need the aether tree beside the clones,
//! `EAGLE_ROOT` and `AERIE_EAGLE_SRC`, and a system C++ compiler; each prints that it skipped when one is absent.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod common;
mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::set_text;
use aerie_lowering::lower::unit_meta::{
    Derived, DerivedRole, TargetPlan, TargetRecord, UnitMeta, Wire,
};
use aerie_replay::Target;
use aether_contract::json::Json;
use aether_contract::types::Exports;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The three kernels of the set tests, as the fixture names them: a plain kernel, a split kernel (two stage units and one that
/// lists them) and an events kernel. All three are in double precision; the fixture holds no small single-precision kernel.
const KERNELS: [&str; 3] = [
    "square_over_c_host",
    "scaled_sum_host",
    "event_untimed_host",
];

/// A device kernel of the fixture.
const DEVICE_KERNEL: &str = "matrix_item_device";

/// The answer of a kernel; `set` is the one asked for the texts of a set.
fn answer(kernel: &str, set: bool) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == kernel)
        .expect("a kernel of the fixture");
    typed::lowered(&call, !set)
}

/// The input of the set text over the units of the answers, in order.
fn input(answers: &[&KernelAnswer]) -> String {
    let units = answers.iter().flat_map(|a| &a.units).map(|u| u.meta.put());
    let counts = answers.iter().map(|a| Json::Num(a.units.len().to_string()));
    Json::Obj(vec![
        ("units".into(), Json::Arr(units.collect())),
        ("answers".into(), Json::Arr(counts.collect())),
    ])
    .to_text()
}

/// The array of the self-check exports a text holds once per library: the layout sizes the loader compares with its own.
const LAYOUT_SIZES: &str = "eagle_layout_sizes[5] =";

/// The texts of an answer that hold the self-check exports.
fn with_block(answer: &KernelAnswer) -> usize {
    let texts = answer.units.iter().flat_map(|u| &u.texts);
    texts.filter(|t| t.text.contains(LAYOUT_SIZES)).count()
}

/// The include line the exports block of a set text needs: the library's layout header, spelled as the units' prelude spells it.
const LAYOUT_HEADER: &str = "#include \"plugin/gref_layout.h\"\n";

#[test]
fn a_request_without_the_block_has_it_in_no_text_and_by_default_in_every_text_of_its_kernel() {
    for kernel in KERNELS {
        // asked alone, every unit text of the kernel carries the block, as it always did
        let alone = answer(kernel, false);
        let texts = alone.units.iter().map(|u| u.texts.len()).sum::<usize>();
        assert_eq!(with_block(&alone), texts, "{kernel}");
        assert_eq!(with_block(&answer(kernel, true)), 0, "{kernel}");
    }
}

#[test]
fn a_set_request_takes_the_block_from_host_texts_only() {
    let block =
        aether_writers::unit::exports(&Exports::Derived, aether_writers::unit::LIBRARY_SIZES)
            .unwrap();
    let texts = |answer: &KernelAnswer| -> Vec<String> {
        let all = answer.units.iter().flat_map(|u| &u.texts);
        all.map(|t| t.text.clone()).collect()
    };
    // a host text loses exactly the block
    let (alone, set) = (answer(KERNELS[0], false), answer(KERNELS[0], true));
    for (with, without) in texts(&alone).iter().zip(texts(&set)) {
        assert!(with.contains(&block) && !without.contains(LAYOUT_SIZES));
        assert_eq!(with.replacen(&block, "", 1), without);
    }
    // a device text is the same text for both values of the member
    let (alone, set) = (answer(DEVICE_KERNEL, false), answer(DEVICE_KERNEL, true));
    let device = texts(&alone);
    assert!(device.iter().all(|t| t.contains(LAYOUT_SIZES)));
    assert_eq!(device, texts(&set));
}

#[test]
fn the_text_of_one_answer_is_its_block_and_its_library_record_after_the_headers() {
    for kernel in KERNELS {
        let (single, set) = (answer(kernel, false), answer(kernel, true));
        let block =
            aether_writers::unit::exports(&Exports::Derived, aether_writers::unit::LIBRARY_SIZES)
                .unwrap();
        let first = single
            .units
            .iter()
            .flat_map(|u| &u.texts)
            .find(|t| t.text.contains(&block));
        assert!(
            first.is_some(),
            "{kernel}: the block is not in the answer's own text"
        );
        let text = set_text(&input(&[&single])).expect("the set text");
        assert_eq!(
            text,
            format!("{LAYOUT_HEADER}{block}{}", single.meta_source),
            "{kernel}"
        );
        // the units of the set-asked answer have the same records, so the same text
        assert_eq!(set_text(&input(&[&set])).unwrap(), text, "{kernel}");
    }
}

#[test]
fn stated_sizes_replace_the_derived_ones() {
    let one = answer(KERNELS[0], true);
    let units = one.units.iter().map(|u| u.meta.put()).collect();
    let sizes = Json::Arr((1..=5).map(|n| Json::Num(n.to_string())).collect());
    let stated = Json::Obj(vec![
        ("units".into(), Json::Arr(units)),
        ("exports".into(), sizes),
    ]);
    let text = set_text(&stated.to_text()).unwrap();
    assert!(
        text.contains("1ull,\n    2ull,\n    3ull,\n    4ull,\n    5ull"),
        "{text}"
    );
}

#[test]
fn an_empty_list_two_units_of_one_name_and_a_record_that_does_not_read_are_refused() {
    let one = answer(KERNELS[0], true);
    let empty = r#"{"units": []}"#;
    let refused = |why: &str, input: &str| {
        let refusal = set_text(input).expect_err(why);
        assert_eq!(
            refusal.kind,
            aether_contract::refuse::RefusalKind::BadRequest,
            "{why}"
        );
        refusal.reason
    };
    assert!(refused("empty", empty).contains("without a unit"));
    let twice = input(&[&one, &one]);
    let said = refused("twice", &twice);
    assert!(
        said.contains("units 0 and 1") && said.contains("square"),
        "{said}"
    );
    let broken = r#"{"units": [{"name": "k"}]}"#;
    refused("broken", broken);
}

/// The include roots and the host build instructions of this machine and the system compiler, from the facts answer.
struct Tools {
    /// The aether tree.
    aether: PathBuf,
    /// The eagle tree.
    eagle: PathBuf,
    /// The root of raptor's integer header, as the cpu library states it.
    raptor: PathBuf,
    /// The root of the door headers.
    door: PathBuf,
    /// The `host_build` record of the facts answer for the system compiler on this machine.
    build: Json,
}

impl Tools {
    /// The trees and the build instructions, when the environment names the trees; a line says what is missing.
    fn found() -> Option<Tools> {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        let (Some(eagle), Some(door)) = (var("EAGLE_ROOT"), var("AERIE_EAGLE_SRC")) else {
            let missing = if var("EAGLE_ROOT").is_none() {
                "EAGLE_ROOT"
            } else {
                "AERIE_EAGLE_SRC"
            };
            common::skipped(Some(missing), &format!("{missing} is not set"));
            return None;
        };
        let Ok(version) = Command::new("c++").arg("--version").output() else {
            common::skipped(None, "no system C++ compiler");
            return None;
        };
        let line = String::from_utf8_lossy(&version.stdout);
        let identity = format!("c++ || {} || 0", line.lines().next().unwrap_or(""));
        // the family is what this compiler's predefined macros state, as the library's own probe reads them
        let macros = Command::new("c++")
            .args(["-dM", "-E", "-x", "c++", "/dev/null"])
            .output()
            .expect("the macros of the system compiler");
        let macros = String::from_utf8_lossy(&macros.stdout);
        let gcc = macros.contains("#define __GNUC__") && !macros.contains("#define __clang__");
        let release = |name: &str| {
            macros
                .lines()
                .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
                .unwrap_or("0")
        };
        let stated = if gcc {
            format!(
                r#"{{"headers":"roots","gcc":true,"gcc_release":"{}.{}"}}"#,
                release("__GNUC__"),
                release("__GNUC_MINOR__")
            )
        } else {
            r#"{"headers":"roots","gcc":false}"#.to_string()
        };
        let stated = aerie_replay::host_stated(&stated).unwrap();
        let answer =
            aerie_replay::answer_host(&identity, &aerie_cpu_lib::host_state::probe(), &stated)
                .expect("the facts of this machine");
        let machine = aether_contract::json::Contract::parse(&answer).unwrap().0;
        let build = machine.get("host_build").expect("host_build").clone();
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let aether = here.join("../../aether");
        let list = std::fs::read_to_string(here.join("../backends/cpu/inputs.txt")).unwrap();
        let cpu = toolkit::inputs::Stated {
            backend: "cpu".into(),
            lines: toolkit::inputs::parse(&list).unwrap(),
            words: vec![],
        };
        let raptor = toolkit::inputs::tree_root(&cpu, &here.join("../.."), "raptor").unwrap();
        Some(Tools {
            aether,
            eagle,
            raptor,
            door,
            build,
        })
    }

    /// Runs an argv template of the build instructions with its places filled; the compiler's own words fail the test.
    fn run(&self, template: &Json, places: &[(&str, String)], objects: &[PathBuf]) {
        let mut argv: Vec<String> = vec![];
        for item in template.arr() {
            let item = item.str().unwrap();
            match item {
                "{compiler}" | "{host_compiler}" => argv.push("c++".into()),
                "{objects}" => {
                    argv.extend(objects.iter().map(|o| o.to_string_lossy().into_owned()));
                }
                "{include:aether}" => argv.push(self.aether.to_string_lossy().into_owned()),
                "{include:eagle}" => argv.push(self.eagle.to_string_lossy().into_owned()),
                "{include:raptor}" => argv.push(self.raptor.to_string_lossy().into_owned()),
                "{include:door}" => argv.push(self.door.to_string_lossy().into_owned()),
                // these builds state no defines
                "{defines}" => {}
                _ => argv.push(
                    places
                        .iter()
                        .find(|(k, _)| *k == item)
                        .map_or(item.into(), |(_, v)| v.clone()),
                ),
            }
        }
        let built = Command::new(&argv[0])
            .args(&argv[1..])
            .output()
            .expect("c++ starts");
        assert!(
            built.status.success(),
            "{argv:?}\n{}",
            String::from_utf8_lossy(&built.stderr)
        );
    }

    /// Compiles a C++ text to an object with the instructions for a unit text, or for the set text when `set`.
    fn object(&self, source: &Path, object: &Path, set: bool) {
        let template = self
            .build
            .get(if set { "compile_set" } else { "compile_unit" })
            .unwrap();
        let places = [
            ("{source}", source.to_string_lossy().into_owned()),
            ("{object}", object.to_string_lossy().into_owned()),
            (
                "{depfile}",
                object.with_extension("d").to_string_lossy().into_owned(),
            ),
        ];
        self.run(template, &places, &[]);
    }

    /// Links objects into one shared library with the instructions of this system.
    fn link(&self, objects: &[PathBuf], library: &Path) {
        let system = if cfg!(target_os = "macos") {
            "macos"
        } else {
            "linux"
        };
        let template = self.build.get("link").unwrap().get(system).unwrap();
        self.run(
            template,
            &[("{output}", library.to_string_lossy().into_owned())],
            objects,
        );
    }
}

/// A folder of this test's own.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aerie_set_text_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The three kernels' answers, asked for the texts of a set.
fn three() -> Vec<KernelAnswer> {
    KERNELS.iter().map(|k| answer(k, true)).collect()
}

#[test]
fn the_text_over_three_kernels_has_one_block_and_one_record_and_compiles() {
    let answers = three();
    let text = set_text(&input(&answers.iter().collect::<Vec<_>>())).expect("the set text");
    let count = |needle: &str| text.matches(needle).count();
    assert_eq!(count(LAYOUT_SIZES), 1);
    assert_eq!(count("eg_unit_library_meta(void)"), 1);
    let Some(tools) = Tools::found() else { return };
    let dir = scratch("compile");
    std::fs::write(dir.join("set.cpp"), &text).unwrap();
    tools.object(&dir.join("set.cpp"), &dir.join("set.o"), true);
}

#[test]
fn a_derived_unit_names_its_primal_by_its_place_in_the_table_of_all_the_answers() {
    let (first, derived) = (answer(KERNELS[0], true), answer("pend_recorded_host", true));
    let of_unit = |text: &str| -> Vec<String> {
        let tails = text.split("M(of_unit, ").skip(1);
        tails
            .map(|t| t.split(')').next().unwrap().to_string())
            .collect()
    };
    // alone, the answer is the table: its derived units name the primal at 0
    let alone = set_text(&input(&[&derived])).expect("the set text");
    assert_eq!(of_unit(&alone), ["0", "0"]);
    // beside another answer, the table puts that answer's units first
    let after = first.units.len().to_string();
    let joined = set_text(&input(&[&first, &derived])).expect("the set text");
    assert_eq!(of_unit(&joined), [after.clone(), after]);
}

#[test]
fn a_recordable_kernels_primal_taping_twin_and_reverse_unit_are_one_table_with_one_block_and_one_record(
) {
    let derived = answer("pend_recorded_host", true);
    let roles: Vec<Option<DerivedRole>> = derived
        .units
        .iter()
        .map(|u| u.meta.derived.as_ref().map(|d| d.role))
        .collect();
    assert_eq!(
        roles,
        [None, Some(DerivedRole::Tape), Some(DerivedRole::StepVjp)]
    );
    let text = set_text(&input(&[&derived])).expect("the set text");
    let count = |needle: &str| text.matches(needle).count();
    assert_eq!(count(LAYOUT_SIZES), 1);
    assert_eq!(count("eg_unit_library_meta(void)"), 1);
    let Some(tools) = Tools::found() else { return };
    let dir = scratch("derived");
    std::fs::write(dir.join("set.cpp"), &text).unwrap();
    tools.object(&dir.join("set.cpp"), &dir.join("set.o"), true);
}

/// A program that opens the library at its first argument, reads the library record and resolves the host entry every unit names.
const DRIVER: &str = r#"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
int main(int, char** argv) {
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("dlopen: %s\n", dlerror()); return 2; }
    auto meta = reinterpret_cast<eg_unit_library_meta_fn>(dlsym(lib, EG_UNIT_LIBRARY_META_SYMBOL));
    if (!meta) { std::printf("no record\n"); return 3; }
    const eg_library_meta* record = meta();
    int missing = 0;
    for (unsigned at = 0; at < record->n_units; ++at) {
        const eg_unit_meta* unit = record->units[at];
        const char* host_entry = nullptr;
        for (int32_t k = 0; k < unit->n_targets; ++k)
            if (std::strcmp(unit->targets[k]->key, EG_TARGET_KEY_HOST) == 0) host_entry = unit->targets[k]->entry;
        void* entry = host_entry ? dlsym(lib, host_entry) : nullptr;
        std::printf("%s %s %s\n", unit->name, host_entry ? host_entry : "-", entry ? "found" : host_entry ? "missing" : "none");
        missing += host_entry && !entry;
    }
    return missing ? 4 : 0;
}
"#;

#[test]
fn the_units_of_three_kernels_and_the_set_text_link_into_one_library_that_resolves_every_entry() {
    let Some(tools) = Tools::found() else { return };
    let dir = scratch("link");
    let answers = three();
    let mut objects = vec![];
    for (kernel, answer) in KERNELS.iter().zip(&answers) {
        for unit in &answer.units {
            for text in unit.texts.iter().filter(|t| t.key == "host") {
                let name = format!("{kernel}_{}", unit.meta.name);
                std::fs::write(dir.join(format!("{name}.cpp")), &text.text).unwrap();
                tools.object(
                    &dir.join(format!("{name}.cpp")),
                    &dir.join(format!("{name}.o")),
                    false,
                );
                objects.push(dir.join(format!("{name}.o")));
            }
        }
    }
    let set = set_text(&input(&answers.iter().collect::<Vec<_>>())).unwrap();
    std::fs::write(dir.join("set.cpp"), set).unwrap();
    tools.object(&dir.join("set.cpp"), &dir.join("set.o"), true);
    objects.push(dir.join("set.o"));
    let library = dir.join(format!(
        "units.{}",
        if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        }
    ));
    tools.link(&objects, &library);
    std::fs::write(dir.join("driver.cpp"), DRIVER).unwrap();
    let built = Command::new("c++")
        .args(["-std=c++17", "-I"])
        .arg(&tools.door)
        .arg(dir.join("driver.cpp"))
        .arg("-o")
        .arg(dir.join("driver"))
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(dir.join("driver"))
        .arg(&library)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&run.stdout).into_owned();
    assert!(run.status.success(), "{said}");
    // the record lists the units in the order given, and each unit with a host text resolves
    let listed: Vec<&str> = said.lines().filter_map(|l| l.split(' ').next()).collect();
    let given: Vec<&str> = answers
        .iter()
        .flat_map(|a| &a.units)
        .map(|u| u.meta.name.as_str())
        .collect();
    assert_eq!(listed, given, "{said}");
    let found = said.lines().filter(|l| l.ends_with(" found")).count();
    assert_eq!(found, objects.len() - 1, "{said}");
    println!(
        "set_text: linked {} objects, every host entry resolved:\n{said}",
        objects.len()
    );
}

/// The device facts answer's `embed` recipe for the nvcc of the stand-in identity, over the documents `documents`.
fn embed_of(documents: &[(&str, &str)]) -> Result<Json, String> {
    let identity =
        "/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0";
    let stated = aerie_replay::device_stated(r#"{"device_release":"12.6"}"#).unwrap();
    let answer =
        aerie_replay::answer_device_over(documents, identity, &stated).map_err(String::from)?;
    let machine = aether_contract::json::Contract::parse(&answer).unwrap().0;
    let build = machine.get("device_build").expect("device_build");
    Ok(build.get("embed").expect("embed").clone())
}

/// The documents of the libraries.
fn shipped() -> &'static [(&'static str, &'static str)] {
    aerie_replay::all_documents()
}

/// The assembler source of an embed recipe for an operating system, with its places filled.
fn embed_source(embed: &Json, system: &str, symbol: &str, path: &Path) -> String {
    let source = embed.get("source").unwrap().get(system).unwrap();
    source
        .str()
        .unwrap()
        .replace("{size_symbol}", &format!("{symbol}_size"))
        .replace("{symbol}", symbol)
        .replace("{image_path}", &path.to_string_lossy())
}

#[test]
fn the_linux_recipe_is_what_the_data_states_it_cannot_be_assembled_here() {
    let embed = embed_of(shipped()).unwrap();
    let text = embed_source(&embed, "linux", "u__image", Path::new("/i.bin"));
    let body = "\t.section .rodata\n\t.balign 16\n\t.globl u__image\n\t.type u__image, %object\nu__image:\n\t.incbin \"/i.bin\"\nu__image__end:\n";
    let rest = "\t.size u__image, .-u__image\n\t.globl u__image_size\n\t.type u__image_size, %object\n\t.balign 8\nu__image_size:\n\t.quad u__image__end - u__image\n\t.size u__image_size, 8\n\t.section .note.GNU-stack,\"\",%progbits\n";
    assert_eq!(text, format!("{body}{rest}"));
    let argv: Vec<&str> = embed
        .get("compile")
        .unwrap()
        .arr()
        .iter()
        .filter_map(Json::str)
        .collect();
    assert_eq!(
        argv,
        [
            "{host_compiler}",
            "-x",
            "assembler",
            "-c",
            "{source}",
            "-o",
            "{object}"
        ]
    );
}

/// The documents with one text of `cuda_image.json` replaced.
fn edited_facts(from: &str, to: &str) -> &'static [(&'static str, &'static str)] {
    let text = aerie_replay::text_of(shipped(), "cuda_image.json");
    assert!(text.contains(from), "{from}");
    aerie_replay::with_document(shipped(), "cuda_image.json", text.replacen(from, to, 1))
}

#[test]
fn each_system_embeds_one_incbin_between_the_symbol_and_its_end_with_no_byte_after_it() {
    let embed = embed_of(shipped()).unwrap();
    // what a line may be between the end label and the size word: names, types, sizes and alignment, never data
    let layout_only = [".size", ".globl", ".type", ".balign", ".p2align"];
    for (system, prefix) in [("linux", ""), ("macos", "_")] {
        let text = embed_source(&embed, system, "u", Path::new("/i.bin"));
        let lines: Vec<&str> = text.lines().collect();
        let at = |label: &str| lines.iter().position(|l| *l == label).expect(label);
        let (start, end) = (at(&format!("{prefix}u:")), at(&format!("{prefix}u__end:")));
        let size = at(&format!("{prefix}u_size:"));
        assert_eq!(&lines[start + 1..end], ["\t.incbin \"/i.bin\""], "{system}");
        for line in &lines[end + 1..size] {
            let directive = line.split_whitespace().next().unwrap();
            assert!(layout_only.contains(&directive), "{system}: {line}");
        }
    }
}

#[test]
fn an_operating_system_without_a_recipe_and_a_key_the_data_does_not_know_are_refused_by_name() {
    let tail = edited_facts("\"compile\":", "\"image_tail\": {}, \"compile\":");
    let said = embed_of(tail).unwrap_err();
    assert!(
        said.contains("cuda_image.json has the unknown key image_tail"),
        "{said}"
    );
    let no_object = edited_facts("\"macos\": [", "\"other\": [");
    let said = embed_of(no_object).unwrap_err();
    assert!(
        said.contains("cuda_image.json has the unknown key other"),
        "{said}"
    );
    let missing = edited_facts("\"linux\": [", "\"other\": [");
    assert!(embed_of(missing).is_err());
}

/// A program that opens the library at its first argument and, for every unit that names a device image, compares the bytes and
/// the size read through the two symbols the record names with the file `<folder>/<unit>.bin` (argv 2).
const IMAGE_READER: &str = r#"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
int main(int, char** argv) {
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("dlopen: %s\n", dlerror()); return 2; }
    auto meta = reinterpret_cast<eg_unit_library_meta_fn>(dlsym(lib, EG_UNIT_LIBRARY_META_SYMBOL));
    const eg_library_meta* record = meta();
    int bad = 0;
    for (unsigned at = 0; at < record->n_units; ++at) {
        const eg_unit_meta* unit = record->units[at];
        const char* image = nullptr;
        const char* image_size = nullptr;
        for (int32_t k = 0; k < unit->n_targets; ++k) {
            const eg_unit_target* target = unit->targets[k];
            if (std::strcmp(target->key, EG_TARGET_KEY_CUDA) != 0) continue;
            for (int32_t f = 0; f < target->n_facts; ++f) {
                const eg_unit_fact* fact = target->facts[f];
                if (std::strcmp(fact->name, EG_FACT_IMAGE) == 0) image = fact->text;
                if (std::strcmp(fact->name, EG_FACT_IMAGE_SIZE) == 0) image_size = fact->text;
            }
        }
        if (!image) continue;
        auto bytes = static_cast<const unsigned char*>(dlsym(lib, image));
        auto size = static_cast<const uint64_t*>(dlsym(lib, image_size));
        std::string path = std::string(argv[2]) + "/" + unit->name + ".bin";
        FILE* f = std::fopen(path.c_str(), "rb");
        std::vector<unsigned char> blob(1 << 20);
        size_t n = f ? std::fread(blob.data(), 1, blob.size(), f) : 0;
        bool same = bytes && size && *size == n && std::memcmp(bytes, blob.data(), n) == 0;
        std::printf("%s %s %zu %s\n", unit->name, same ? "same" : "DIFFERENT", n, image);
        bad += !same;
    }
    return bad ? 4 : 0;
}
"#;

#[test]
fn images_embedded_by_the_recipe_are_read_back_byte_for_byte_through_the_symbols_the_record_names()
{
    let Some(tools) = Tools::found() else { return };
    let embed = embed_of(shipped()).unwrap();
    let system = if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let dir = scratch("embed");
    let units = ["matrix_item_device", "forward_edges_device"];
    let answers: Vec<KernelAnswer> = units.iter().map(|k| answer(k, true)).collect();
    let mut objects = vec![];
    for (at, unit) in answers.iter().flat_map(|a| &a.units).enumerate() {
        let meta = &unit.meta;
        let symbol = meta
            .record("cuda")
            .and_then(|record| record.text("image"))
            .expect("a device unit")
            .to_string();
        // a blob of known bytes in place of the image, which needs a device compiler that is not on this machine
        // (a zero byte and a 0xff byte first, and a length that is no multiple of the 16-byte alignment)
        let mut blob: Vec<u8> = (0..4001 + 37 * at)
            .map(|i| (i * 31 + at * 7 + i / 251) as u8)
            .collect();
        blob[..2].copy_from_slice(&[0x00, 0xff]);
        let path = dir.join(format!("{}.bin", meta.name));
        std::fs::write(&path, &blob).unwrap();
        let source = dir.join(format!("{}.s", meta.name));
        std::fs::write(&source, embed_source(&embed, system, &symbol, &path)).unwrap();
        let place = [
            ("{source}", source.to_string_lossy().into_owned()),
            (
                "{object}",
                dir.join(format!("{}.o", meta.name))
                    .to_string_lossy()
                    .into_owned(),
            ),
        ];
        tools.run(embed.get("compile").unwrap(), &place, &[]);
        objects.push(dir.join(format!("{}.o", meta.name)));
    }
    let all: Vec<&KernelAnswer> = answers.iter().collect();
    std::fs::write(dir.join("set.cpp"), set_text(&input(&all)).unwrap()).unwrap();
    tools.object(&dir.join("set.cpp"), &dir.join("set.o"), true);
    objects.push(dir.join("set.o"));
    let library = dir.join(format!(
        "units.{}",
        if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        }
    ));
    tools.link(&objects, &library);
    std::fs::write(dir.join("reader.cpp"), IMAGE_READER).unwrap();
    let built = Command::new("c++")
        .args(["-std=c++17", "-I"])
        .arg(&tools.door)
        .arg(dir.join("reader.cpp"))
        .arg("-o")
        .arg(dir.join("reader"))
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(dir.join("reader"))
        .arg(&library)
        .arg(&dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&run.stdout).into_owned();
    assert!(run.status.success(), "{said}");
    assert_eq!(
        said.lines().filter(|l| l.contains(" same ")).count(),
        2,
        "{said}"
    );
    println!("set_text: two embedded images read back byte for byte:\n{said}");
}

#[test]
fn answer_counts_that_wrap_around_to_the_number_of_units_are_refused_by_name() {
    let one = answer(KERNELS[0], true);
    let mut text = input(&[&one]);
    let units = one.units.len();
    // two counts of 2^63 - 1 and a third that brings the sum, taken modulo 2^64, back to the number of units
    let wild = format!(
        r#""answers": [9223372036854775807, 9223372036854775807, {}]"#,
        units + 2
    );
    let at = text.find(r#""answers""#).expect("the answers member");
    let end = text[at..].find(']').expect("the end of the counts") + at + 1;
    text.replace_range(at..end, &wild);
    let why = set_text(&text).unwrap_err();
    assert!(why.reason.contains("answers"), "{}", why.reason);
}

/// The answer of the first kernel with a record of each target in `keys`, the host one stating `plan` when given.
fn two_targets(keys: &[&str], plan: Option<&TargetPlan>) -> KernelAnswer {
    let mut answer = answer(KERNELS[0], true);
    let meta = &mut answer.units[0].meta;
    let record = |key: &str| TargetRecord {
        key: key.into(),
        entry: Some(format!("{key}_entry")),
        plan: plan.filter(|_| key == "host").cloned(),
        ..TargetRecord::default()
    };
    meta.targets = keys.iter().map(|key| record(key)).collect();
    answer
}

/// How many units the library record of a set text lists.
fn listed(text: &str) -> usize {
    let at = text.find("M(n_units, ").expect("the library record") + "M(n_units, ".len();
    let end = text[at..].find('u').expect("the count");
    text[at..at + end].parse().expect("a count")
}

#[test]
fn a_file_two_targets_load_holds_a_unit_once_per_distinct_plan() {
    let stated = |digest: &str| {
        let alone = two_targets(&["host"], None);
        TargetPlan {
            digest: digest.repeat(32),
            ..alone.units[0].meta.plan()
        }
    };
    let top = &two_targets(&["cuda", "host"], None).units[0].meta.digest;
    let differing = two_targets(&["cuda", "host"], Some(&stated("ab")));
    let text = set_text(&input(&[&differing])).unwrap();
    assert_eq!(
        listed(&text),
        2,
        "an entry for the plan and one for the rest"
    );
    assert!(text.contains("0xab"), "the host plan's digest");
    let top_bytes = format!(
        "0x{:02x}, 0x{:02x}",
        u8::from_str_radix(&top[0..2], 16).unwrap(),
        u8::from_str_radix(&top[2..4], 16).unwrap()
    );
    assert!(
        text.contains(&top_bytes),
        "the top digest of the target without a plan"
    );
    for key in ["cuda", "host"] {
        let own = format!("M(key, \"{key}\")");
        assert_eq!(
            text.matches(&own).count(),
            1,
            "{key}: one record, in its own entry"
        );
    }
    // the plan equal to the unit's own: one entry that holds both records
    let alike = two_targets(
        &["cuda", "host"],
        Some(&two_targets(&["host"], None).units[0].meta.plan()),
    );
    let shared = set_text(&input(&[&alike])).unwrap();
    assert_eq!(listed(&shared), 1, "targets that agree share one entry");
    assert_eq!(shared.matches("M(key, ").count(), 2, "both records in it");
}

#[test]
fn a_file_of_one_target_holds_one_entry_per_unit_as_that_library_states_it() {
    let alone = two_targets(&["host"], None);
    let text = set_text(&input(&[&alone])).unwrap();
    assert_eq!(listed(&text), alone.units.len());
    let stated = TargetPlan {
        digest: "cd".repeat(32),
        ..alone.units[0].meta.plan()
    };
    let planned = two_targets(&["host"], Some(&stated));
    let text = set_text(&input(&[&planned])).unwrap();
    assert_eq!(
        listed(&text),
        planned.units.len(),
        "no second entry for the one target"
    );
    assert!(text.contains("0xcd"), "the entry is the plan's");
}

#[test]
fn two_different_units_of_one_name_are_refused_whatever_their_digests() {
    let one = answer(KERNELS[0], true);
    let refusal = set_text(&input(&[&one, &one])).expect_err("the same unit twice");
    assert!(refusal.reason.contains("both named"), "{}", refusal.reason);
    let mut other = one.clone();
    other.units[0].meta.digest = "ee".repeat(32);
    let refusal = set_text(&input(&[&one, &other])).expect_err("a name clash of two units");
    assert!(refusal.reason.contains("both named"), "{}", refusal.reason);
}

#[test]
fn a_unit_whose_plans_state_one_digest_is_refused_naming_it_and_both_targets() {
    let one = answer(KERNELS[0], true);
    let name = one.units[0].meta.name.clone();
    let mut planned = two_targets(&["cuda", "host"], None);
    let own = planned.units[0].meta.plan();
    // a plan that differs from the unit's own in the finish alone keeps the walk's digest
    let other = TargetPlan {
        flags: own.flags | 1,
        ..own
    };
    planned.units[0].meta.targets[1].plan = Some(other);
    let refusal = set_text(&input(&[&planned])).expect_err("two entries under one digest");
    for word in [name.as_str(), "cuda", "host", "one digest"] {
        assert!(refusal.reason.contains(word), "{word}: {}", refusal.reason);
    }
}

/// The values `M(of_unit, N)` a set text states, in table order.
fn primals_named(text: &str) -> Vec<usize> {
    text.match_indices("M(of_unit, ")
        .map(|(at, found)| {
            let from = at + found.len();
            text[from..from + text[from..].find(')').unwrap()]
                .parse()
                .unwrap()
        })
        .collect()
}

/// A primal of the first kernel and a derivative of it, each with the records of the targets given and the plan stated to the
/// targets named.
fn pair(primal_plan: bool, derived_plan: bool) -> KernelAnswer {
    let mut pair = two_targets(&["cuda", "host"], None);
    let stated = |meta: &UnitMeta| TargetPlan {
        digest: "ab".repeat(32),
        ..meta.plan()
    };
    let mut derived = pair.units[0].clone();
    derived.meta.name = format!("{}_derived", derived.meta.name);
    derived.meta.digest = "cd".repeat(32);
    derived.meta.derived = Some(Derived::default());
    if primal_plan {
        let plan = stated(&pair.units[0].meta);
        pair.units[0].meta.targets[1].plan = Some(plan);
    }
    if derived_plan {
        let plan = TargetPlan {
            digest: "ef".repeat(32),
            ..stated(&derived.meta)
        };
        derived.meta.targets[1].plan = Some(plan);
    }
    pair.units.push(derived);
    pair
}

#[test]
fn a_derived_entry_names_the_entry_of_its_primal_for_the_same_targets() {
    // the primal has an entry per target and the derivative states one digest for both: no entry can name both primals
    let refusal = set_text(&input(&[&pair(true, false)])).expect_err("one digest, two primals");
    for word in [
        "square_samples_derived",
        "cuda",
        "host",
        "its primal has an entry for each",
    ] {
        assert!(refusal.reason.contains(word), "{word}: {}", refusal.reason);
    }
    // each states its own digest: an entry each, each naming its own target's primal
    let text = set_text(&input(&[&pair(true, true)])).unwrap();
    assert_eq!(listed(&text), 4);
    assert_eq!(
        primals_named(&text),
        [0, 1],
        "each derivative entry names its own target's primal"
    );
    // the primal has one entry and the derivative one per target: both name the one primal
    let text = set_text(&input(&[&pair(false, true)])).unwrap();
    assert_eq!(listed(&text), 3);
    assert_eq!(primals_named(&text), [0, 0]);
    // the two agree: one entry each
    let text = set_text(&input(&[&pair(false, false)])).unwrap();
    assert_eq!(listed(&text), 2);
    assert_eq!(primals_named(&text), [0]);
}

#[test]
fn the_set_text_of_one_library_alone_ends_with_the_meta_that_library_wrote_for_the_answer() {
    let mut checked = 0;
    for call in typed::calls() {
        for target in [Target::Host, Target::Device] {
            let request = typed::request_for(&call, target, true);
            let alone = typed::run(&call, &request).unwrap();
            let text = set_text(&input(&[&alone])).unwrap();
            assert!(text.starts_with(LAYOUT_HEADER), "{}", call.name);
            assert!(
                text.ends_with(&alone.meta_source),
                "{} {target:?}: one library's file registers what that library wrote",
                call.name
            );
            checked += 1;
        }
    }
    assert!(checked >= 50, "{checked} libraries alone");
}

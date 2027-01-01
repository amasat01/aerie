//! The store: a published build reads back what was written, two publishers of one key leave one build, a file cut short
//! is refused by name, and a reset leaves no folder of the layout.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use aerie_record::json::emit;
use aerie_record::refusal::{Kind, Refusal};
use aerie_record::store::{publish, published, reset, Ask, BuildRecord, Layout};
use codec::json::{parse, J};
use std::path::{Path, PathBuf};

/// The inputs of a publish whose files lie in `work`: two units (the second a stage with no build), built for two targets,
/// linked into `work/linked.so`.
fn inputs(work: &Path) -> String {
    std::fs::write(work.join("linked.so"), b"the set library").unwrap();
    std::fs::write(work.join("k.c"), b"int k(void) { return 0; }").unwrap();
    std::fs::write(work.join("k.o"), b"object").unwrap();
    std::fs::write(work.join("k.img.src"), b"image source").unwrap();
    std::fs::write(work.join("k.img"), b"image").unwrap();
    let stage = common::description("k_1", "base", &["dev", "host"], None);
    let unit = common::description("k", "base", &["dev", "host"], None);
    let file = |name: &str| J::Str(work.join(name).display().to_string().into());
    let build = |artifact: &str, source: &str| {
        J::Obj(
            vec![
                ("artifact".into(), J::Str(artifact.to_string().into())),
                ("source".into(), J::Str(source.to_string().into())),
                ("format".into(), J::Str("object".into())),
                ("key".into(), J::Str("slot".into())),
                ("hit".into(), J::Bool(false)),
                (
                    "files".into(),
                    J::Obj(
                        vec![
                            (artifact.to_string().into(), file(artifact)),
                            (source.to_string().into(), file(source)),
                        ]
                        .into(),
                    ),
                ),
                ("figures".into(), parse("{}").unwrap()),
                ("seconds".into(), parse("0.5").unwrap()),
                (
                    "report".into(),
                    parse(
                        r#"{"argv":["/machine/cc","k.c"],"seconds":0.5,"complaint_lines":2,"complaint":"k.c:1:5: warning: unused variable\nnote: here"}"#,
                    )
                    .unwrap(),
                ),
                ("launch".into(), parse(r#"{"registers":32}"#).unwrap()),
            ]
            .into(),
        )
    };
    // the ask as the merge makes it: the step's target id under `key`, the machine answer as its text
    let call = |aerie: &str, target: &str| {
        parse(&format!(
            r#"{{"aerie":"{aerie}","unit":"k","ask":{{"name":"k","key":"{target}","machine":"{{\"key\":\"m\",\"stated\":{{\"cores\":14}}}}"}}}}"#
        ))
        .unwrap()
    };
    let units = J::Arr(
        vec![
            J::Obj(
                vec![
                    ("meta".into(), parse(r#"{"name":"k"}"#).unwrap()),
                    ("description".into(), parse(&unit.to_json()).unwrap()),
                ]
                .into(),
            ),
            J::Obj(
                vec![
                    ("meta".into(), parse(r#"{"name":"k_1"}"#).unwrap()),
                    ("description".into(), parse(&stage.to_json()).unwrap()),
                ]
                .into(),
            ),
        ]
        .into(),
    );
    emit(&J::Obj(
        vec![
            ("where".into(), J::Str("store".into())),
            ("key".into(), J::Str("c3".repeat(32).into())),
            ("name".into(), J::Str("bundle".into())),
            (
                "answer".into(),
                J::Obj(
                    vec![
                        ("units".into(), units),
                        (
                            "builds".into(),
                            J::Arr(vec![call("base", "host"), call("lead", "dev")].into()),
                        ),
                    ]
                    .into(),
                ),
            ),
            (
                "builds".into(),
                J::Arr(vec![build("k.o", "k.c"), build("k.img", "k.img.src")].into()),
            ),
            (
                "link".into(),
                J::Obj(vec![("library".into(), file("linked.so"))].into()),
            ),
        ]
        .into(),
    ))
}

/// A published build under a fresh root: the root, the folder and the answer.
fn one_build(tag: &str) -> (common::Scratch, PathBuf, String) {
    let root = common::fresh(tag);
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    let answer = publish(&inputs(&work), &root).unwrap();
    (root, folder, answer)
}

/// The names in `folder`, sorted.
fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The refusal of reading `folder` back.
fn refusal(folder: &Path) -> String {
    let why = published(folder, &Ask::Any).expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    why.message
}

#[test]
fn a_published_build_reads_back_what_it_writes() {
    let (_root, folder, answer) = one_build("readback");
    assert_eq!(published(&folder, &Ask::Any).unwrap(), answer);
    let record = BuildRecord::from_json(&answer).unwrap().to_json();
    assert_eq!(
        std::fs::read_to_string(folder.join("published.json")).unwrap(),
        record
    );
    assert_eq!(
        parse(&answer).unwrap().get("place").and_then(J::str),
        Some(folder.display().to_string().as_str())
    );
    assert_eq!(
        names(&folder),
        ["bundle.so", "k.c", "k.img.src", "k.so", "published.json"]
    );
    assert_eq!(
        std::fs::read_link(folder.join("k.so")).unwrap(),
        Path::new("bundle.so")
    );
    assert_eq!(
        std::fs::read(folder.join("bundle.so")).unwrap(),
        b"the set library"
    );
}

#[test]
fn a_published_build_states_its_library_its_loader_and_each_unit_with_its_build_members() {
    let (_root, _, answer) = one_build("members");
    let record = BuildRecord::from_json(&answer).unwrap();
    assert_eq!(record.key, "c3".repeat(32));
    assert_eq!(record.library, "bundle.so");
    assert_eq!(record.loads, "base");
    let units: Vec<&str> = record.units.iter().map(|u| u.name.as_str()).collect();
    assert_eq!(units, ["k", "k_1"]);
    let built = |unit: usize, target: usize| {
        record.units[unit].description.targets[target]
            .1
            .built
            .is_some()
    };
    assert!(
        built(0, 0) && built(0, 1),
        "both targets of the built unit carry their build members"
    );
    assert!(
        !built(1, 0) && !built(1, 1),
        "a unit with no build carries none"
    );
    let stated = &record.units[0].description.targets[1]
        .1
        .built
        .as_ref()
        .unwrap()
        .stated;
    assert_eq!(emit(stated), r#"{"cores":14}"#);
    let digest = codec::sha256::hex(record.units[0].description.to_json().as_bytes());
    assert_eq!(record.units[0].digest, digest);
    let files: Vec<&str> = record.files.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(files, ["bundle.so", "k.c", "k.img.src", "k.so"]);
    assert_eq!(record.files[0].1, codec::sha256::hex(b"the set library"));
}

/// The publish of a build adds the members of the build to a target's record and keeps every member the lowering stated there: the
/// block and team its library fixed and the plan it states in place of the shared description.
#[test]
fn a_publish_with_the_figures_of_a_build_keeps_the_block_the_team_and_the_plan_of_each_target() {
    let root = common::fresh("stated");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let stated = r#""facts":{"compiler":"cc 1","image_size":4096},"block":256,"team":{"threads":256,"lanes":8,"warps":1},"plan":{"stages":[],"cells":["c"]}"#;
    let text = inputs(&work).replacen(
        r#""facts":{"compiler":"cc 1","image_size":4096}"#,
        stated,
        1,
    );
    assert!(
        text.contains(r#""block":256"#),
        "the inputs state the block"
    );
    let answer = publish(&text, &root).unwrap();
    let place = PathBuf::from(
        parse(&answer)
            .unwrap()
            .get("place")
            .and_then(J::str)
            .unwrap(),
    );
    let record = parse(&std::fs::read_to_string(place.join("published.json")).unwrap()).unwrap();
    let units = record.get("units").unwrap().arr();
    let kept = units
        .iter()
        .filter_map(|u| u.get("description")?.get("targets")?.get("dev"))
        .filter(|t| t.get("block").is_some())
        .collect::<Vec<_>>();
    assert_eq!(kept.len(), 1, "one record states the block");
    let target = kept[0];
    assert_eq!(target.get("block").map(emit), Some("256".into()));
    assert_eq!(
        target.get("team").map(emit),
        Some(r#"{"threads":256,"lanes":8,"warps":1}"#.into())
    );
    assert_eq!(
        target.get("plan").map(emit),
        Some(r#"{"stages":[],"cells":["c"]}"#.into())
    );
    for member in [
        "format",
        "figures",
        "measured",
        "stated",
        "seconds",
        "complaint",
    ] {
        assert!(
            target.get(member).is_some(),
            "the build's {member} is added"
        );
    }
}

#[test]
fn a_second_publish_of_one_key_writes_nothing_and_answers_the_first() {
    use std::os::unix::fs::MetadataExt;
    let (root, folder, answer) = one_build("second");
    let state = |path: &Path| {
        let meta = std::fs::symlink_metadata(path).unwrap();
        (meta.ino(), meta.mtime(), meta.mtime_nsec(), meta.len())
    };
    let watched = |f: &Path| -> Vec<_> {
        [f.to_path_buf()]
            .into_iter()
            .chain(names(f).iter().map(|n| f.join(n)))
            .map(|p| state(&p))
            .collect()
    };
    let before = watched(&folder);
    std::fs::write(root.join("work/k.c"), b"changed after the first publish").unwrap();
    assert_eq!(publish(&inputs(&root.join("work")), &root).unwrap(), answer);
    assert_eq!(
        watched(&folder),
        before,
        "the folder and every entry keep their inode, time and size"
    );
    assert_eq!(
        std::fs::read(folder.join("k.c")).unwrap(),
        b"int k(void) { return 0; }"
    );
}

#[test]
fn two_writers_of_one_key_leave_one_whole_build_and_no_private_folder() {
    let root = common::fresh("writers");
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    let works: Vec<PathBuf> = (0..2).map(|i| root.join(format!("work{i}"))).collect();
    let texts: Vec<String> = works
        .iter()
        .map(|w| {
            std::fs::create_dir_all(w).unwrap();
            inputs(w)
        })
        .collect();
    for _ in 0..20 {
        let _ = std::fs::remove_dir_all(&folder);
        let gate = std::sync::Barrier::new(2);
        let answers: Vec<String> = std::thread::scope(|s| {
            let runs: Vec<_> = texts
                .iter()
                .map(|t| {
                    s.spawn(|| {
                        gate.wait();
                        publish(t, &root).unwrap()
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(
            answers[0], answers[1],
            "both writers answer the one build present"
        );
        assert_eq!(published(&folder, &Ask::Any).unwrap(), answers[0]);
        assert_eq!(
            names(folder.parent().unwrap()),
            [folder.file_name().unwrap().to_string_lossy()]
        );
    }
}

#[test]
fn a_file_cut_short_is_refused_by_name() {
    let (_root, folder, _) = one_build("cut");
    let source = folder.join("k.c");
    let whole = std::fs::read(&source).unwrap();
    std::fs::write(&source, &whole[..whole.len() / 2]).unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: k.c does not match its digest; build again",
            folder.display()
        )
    );
    std::fs::remove_file(&source).unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: k.c does not match its digest; build again",
            folder.display()
        )
    );
}

#[test]
fn a_build_record_whose_description_is_refused_gives_the_reason() {
    let (_root, folder, answer) = one_build("reason");
    let planted = answer.replacen(
        "\"description\":{",
        "\"description\":{\"schema_version\":3,",
        1,
    );
    assert_ne!(planted, answer);
    std::fs::write(folder.join("published.json"), planted).unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: published.json is not a build record (unit 'k' states schema_version 3: a 0.7 sidecar; this release reads unit descriptions of schema v2; build again); build again",
            folder.display()
        )
    );
}

#[test]
fn a_build_record_cut_short_or_absent_is_refused_by_name() {
    let (_root, folder, answer) = one_build("record");
    std::fs::write(folder.join("published.json"), &answer[..answer.len() / 2]).unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: published.json is not a build record (the build record cannot be read as JSON: json: the text ends early); build again",
            folder.display()
        )
    );
    std::fs::remove_file(folder.join("published.json")).unwrap();
    assert_eq!(
        refusal(&folder),
        format!("{}: holds no published.json", folder.display())
    );
}

#[test]
fn a_publish_over_a_damaged_build_replaces_it() {
    let (root, folder, answer) = one_build("damaged");
    std::fs::write(folder.join("k.c"), b"torn").unwrap();
    assert_eq!(publish(&inputs(&root.join("work")), &root).unwrap(), answer);
    assert_eq!(published(&folder, &Ask::Any).unwrap(), answer);
    assert_eq!(names(folder.parent().unwrap()).len(), 1);
}

#[test]
fn a_publish_into_a_folder_that_holds_other_files_is_refused() {
    let root = common::fresh("occupied");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("notes.txt"), b"keep").unwrap();
    let why = publish(&inputs(&work), &root).expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    assert_eq!(why.message, foreign(&folder, "notes.txt"));
    assert_eq!(std::fs::read(folder.join("notes.txt")).unwrap(), b"keep");
    assert!(
        !root.join("store.json").exists(),
        "a folder outside a store's layout marks no root"
    );
}

/// The refusal of a publish into `folder`, which holds the entry `entry` no build writes.
fn foreign(folder: &Path, entry: &str) -> String {
    format!("{}: holds '{entry}', which a build does not write; nothing was moved or removed: publish into another folder", folder.display())
}

/// Every entry under `folder`, with the bytes of each file, sorted: what a refused call must leave as it was.
fn listing(folder: &Path) -> Vec<(String, Vec<u8>)> {
    let mut all = vec![];
    for name in names(folder) {
        let path = folder.join(&name);
        if path.is_dir() {
            all.extend(
                listing(&path)
                    .into_iter()
                    .map(|(n, b)| (format!("{name}/{n}"), b)),
            );
            all.push((format!("{name}/"), vec![]));
        } else {
            all.push((name, std::fs::read(&path).unwrap()));
        }
    }
    all
}

#[test]
fn a_folder_holding_foreign_entries_and_a_foreign_record_is_refused_and_left_as_it_was() {
    let root = common::fresh("foreign");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    std::fs::create_dir_all(folder.join("sub")).unwrap();
    std::fs::write(folder.join("sub/kept.txt"), b"mine").unwrap();
    std::fs::write(folder.join("a.txt"), b"mine too").unwrap();
    std::fs::write(folder.join("published.json"), br#"{"not":"a record"}"#).unwrap();
    let before = listing(&folder);
    let why = publish(&inputs(&work), &root).expect_err("refused");
    assert_eq!(
        (why.kind, why.message),
        (Kind::Io, foreign(&folder, "a.txt"))
    );
    assert_eq!(listing(&folder), before);
    std::fs::remove_file(folder.join("a.txt")).unwrap();
    let why = publish(&inputs(&work), &root).expect_err("refused");
    assert_eq!(why.message, foreign(&folder, "sub"));
    assert_eq!(names(&folder), ["published.json", "sub"]);
}

#[test]
fn inputs_that_disagree_are_refused_by_name() {
    let root = common::fresh("disagree");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let text = inputs(&work);
    let folder = root.join("out");
    let refused = |text: &str| {
        let why = publish(text, &root).expect_err("refused");
        assert_eq!(why.kind, Kind::BadRequest);
        why.message
    };
    assert_eq!(
        refused(&text.replacen(r#""key":"dev""#, r#""key":"far""#, 1)),
        "the build of unit 'k' is for target 'far', which its description does not state"
    );
    assert_eq!(
        refused(&text.replacen(r#""name":"bundle""#, r#""name":"../up""#, 1)),
        "the library name '../up' is not a plain file name"
    );
    let J::Obj(mut members) = parse(&text).unwrap() else {
        panic!("an object")
    };
    if let Some((_, J::Arr(builds))) = members.to_mut().iter_mut().find(|(n, _)| n == "builds") {
        builds.to_mut().pop();
    }
    assert_eq!(
        refused(&emit(&J::Obj(members))),
        "the publish inputs state 1 build answers for 2 build calls of the answer"
    );
    assert!(refused(r#"{"key" 1}"#).starts_with("the publish inputs cannot be read as JSON"));
    assert_eq!(
        refused(&text.replacen(r#""loads":"base""#, r#""loads":"lead""#, 1)),
        "the units 'k' and 'k_1' are loaded by 'lead' and 'base'; the units of one build are loaded by one backend"
    );
    assert!(!folder.exists());
}

#[test]
fn reset_removes_the_four_folders_of_the_layout_and_nothing_else() {
    let (root, _, _) = one_build("reset");
    for folder in ["units/ab/key", "headers/d", "jobs/1", "deploy/x", "ab/y"] {
        std::fs::create_dir_all(root.join(folder)).unwrap();
    }
    std::fs::write(root.join("notes.txt"), b"keep").unwrap();
    let answer = reset(&root).unwrap();
    assert_eq!(answer, r#"{"removed":["builds","headers","jobs","units"]}"#);
    assert_eq!(
        names(&root),
        ["ab", "deploy", "notes.txt", "store.json", "work"]
    );
    assert_eq!(reset(&root).unwrap(), r#"{"removed":[]}"#);
    assert_eq!(reset(&root.join("absent")).unwrap(), r#"{"removed":[]}"#);
    let layout = Layout::new(&root);
    assert_eq!(layout.units(), root.join("units"));
    assert_eq!(layout.build("k"), root.join("builds/k"));
}

#[test]
fn reset_refuses_a_root_without_the_store_marker_and_removes_nothing() {
    let root = common::fresh("unmarked");
    for folder in ["ab/key", "builds/key", "deploy/sha"] {
        std::fs::create_dir_all(root.join(folder)).unwrap();
        std::fs::write(root.join(folder).join("f"), b"old").unwrap();
    }
    let before = listing(&root);
    let why = reset(&root).expect_err("refused");
    assert_eq!(why.kind, Kind::BadRequest);
    assert_eq!(
        why.message,
        format!(
            "{} holds no store.json, so it is not a store this library wrote and nothing was removed; delete an old cache folder by hand",
            root.display()
        )
    );
    assert_eq!(listing(&root), before);
}

#[test]
fn the_first_publish_under_a_root_writes_the_store_marker() {
    let (root, _, _) = one_build("marker");
    assert_eq!(
        std::fs::read_to_string(root.join("store.json")).unwrap(),
        r#"{"format":"aerie-store","version":1}"#
    );
}

#[test]
fn a_private_folder_left_by_a_killed_publish_is_removed_by_the_next_publish_and_by_reset() {
    let (root, folder, answer) = one_build("killed");
    let builds = folder.parent().unwrap().to_path_buf();
    let left = builds.join(format!(".{}.99999.0.part", "c3".repeat(32)));
    std::fs::create_dir_all(&left).unwrap();
    std::fs::write(left.join("k.c"), b"half").unwrap();
    assert_eq!(publish(&inputs(&root.join("work")), &root).unwrap(), answer);
    assert!(!left.exists(), "the next publish of the key removes it");
    std::fs::create_dir_all(&left).unwrap();
    reset(&root).unwrap();
    assert!(
        !builds.exists() && !left.exists(),
        "reset removes it with the builds"
    );
}

/// Set in a child process: the path of a publish's inputs and the folder it publishes into, one per line.
const CHILD: &str = "AERIE_RECORD_PUBLISH_CHILD";

#[test]
#[ignore = "the child publisher of two_processes_publishing_one_key_leave_one_whole_build"]
fn child_publisher() {
    let Ok(spec) = std::env::var(CHILD) else {
        return;
    };
    let (inputs, root) = spec.split_once('\n').unwrap();
    let answer = publish(&std::fs::read_to_string(inputs).unwrap(), Path::new(root)).unwrap();
    println!("<answer>{answer}</answer>");
}

#[test]
fn two_processes_publishing_one_key_leave_one_whole_build() {
    let root = common::fresh("processes");
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    let specs: Vec<String> = (0..2)
        .map(|i| {
            let work = root.join(format!("work{i}"));
            std::fs::create_dir_all(&work).unwrap();
            std::fs::write(work.join("inputs.json"), inputs(&work)).unwrap();
            format!("{}\n{}", work.join("inputs.json").display(), root.display())
        })
        .collect();
    for _ in 0..4 {
        let _ = std::fs::remove_dir_all(&folder);
        let children: Vec<_> = specs
            .iter()
            .map(|spec| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "child_publisher",
                        "--nocapture",
                        "--test-threads=1",
                    ])
                    .env(CHILD, spec)
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        let answers: Vec<String> = children
            .into_iter()
            .map(|child| {
                let out = child.wait_with_output().unwrap();
                assert!(out.status.success());
                let text = String::from_utf8(out.stdout).unwrap();
                let start = text.find("<answer>").unwrap() + "<answer>".len();
                text[start..text.find("</answer>").unwrap()].to_string()
            })
            .collect();
        assert_eq!(
            answers[0], answers[1],
            "both processes answer the one build present"
        );
        assert_eq!(published(&folder, &Ask::Any).unwrap(), answers[0]);
        assert_eq!(
            names(folder.parent().unwrap()),
            [folder.file_name().unwrap().to_string_lossy()]
        );
    }
}

#[test]
fn a_record_stating_a_member_twice_is_refused_by_name() {
    let (_root, _, answer) = one_build("twice");
    let planted = answer.replacen(r#""loads":"base","#, r#""loads":"base","loads":"lead","#, 1);
    assert_eq!(
        BuildRecord::from_json(&planted).unwrap_err().message,
        "the member 'loads' is stated twice in the build record"
    );
}

#[test]
fn a_folder_where_the_record_lists_a_file_is_refused_and_left_as_it_was() {
    let (root, folder, _) = one_build("listed_folder");
    std::fs::remove_file(folder.join("k.c")).unwrap();
    std::fs::create_dir_all(folder.join("k.c")).unwrap();
    std::fs::write(folder.join("k.c/notes.txt"), b"mine").unwrap();
    let before = listing(&folder);
    let why = publish(&inputs(&root.join("work")), &root).expect_err("refused");
    assert_eq!((why.kind, why.message), (Kind::Io, foreign(&folder, "k.c")));
    assert_eq!(listing(&folder), before);
}

#[test]
fn a_publish_refused_on_a_foreign_file_marks_no_root_so_reset_removes_nothing() {
    let root = common::fresh("refused_marks");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("notes.txt"), b"keep").unwrap();
    let before = listing(&root);
    publish(&inputs(&work), &root).expect_err("refused");
    assert!(
        !root.join("store.json").exists(),
        "a refused publish wrote the store marker"
    );
    let why = reset(&root).expect_err("an unmarked root is refused");
    assert_eq!(why.kind, Kind::BadRequest);
    let after = listing(&root);
    let mut expected = before;
    expected.sort();
    let mut after = after;
    after.sort();
    // the inputs call wrote its own files under work/: compare what the foreign folder held
    assert_eq!(std::fs::read(folder.join("notes.txt")).unwrap(), b"keep");
    assert_eq!(names(&folder), ["notes.txt"]);
    assert!(expected.iter().all(|entry| after.contains(entry)));
}

#[test]
fn a_root_that_held_a_layout_folder_gets_its_build_but_no_marker_and_reset_refuses_it() {
    let root = common::fresh("dirty");
    let work = root.join("work");
    std::fs::create_dir_all(root.join("builds/other")).unwrap();
    std::fs::write(root.join("builds/other/file"), b"foreign").unwrap();
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    publish(&inputs(&work), &root).unwrap();
    assert!(published(&folder, &Ask::Any).is_ok());
    assert!(!root.join("store.json").exists(), "a used root was marked");
    let before = listing(&root);
    let why = reset(&root).expect_err("an unmarked root is refused");
    assert_eq!(why.kind, Kind::BadRequest);
    assert_eq!(listing(&root), before);
}

#[test]
fn a_clean_root_is_marked_by_its_first_publish_and_stays_marked_by_the_second() {
    let (root, _, _) = one_build("clean_twice");
    assert!(root.join("store.json").is_file());
    let work = root.join("work");
    let again = inputs(&work).replace(&"c3".repeat(32), &"d4".repeat(32));
    publish(&again, &root).unwrap();
    assert!(root.join("store.json").is_file());
    assert_eq!(reset(&root).unwrap(), r#"{"removed":["builds"]}"#);
}

#[test]
fn two_processes_making_the_first_publish_into_a_clean_root_leave_it_marked() {
    // the rule: a publisher that finds no layout folder writes the marker before it creates one, so a root that
    // another process has started to fill was marked by that process first
    for round in 0..4 {
        let root = common::fresh(&format!("first_{round}"));
        let folder = Layout::new(&root).build(&"c3".repeat(32));
        let specs: Vec<String> = (0..2)
            .map(|i| {
                let work = root.join(format!("work{i}"));
                std::fs::create_dir_all(&work).unwrap();
                std::fs::write(work.join("inputs.json"), inputs(&work)).unwrap();
                format!("{}\n{}", work.join("inputs.json").display(), root.display())
            })
            .collect();
        let children: Vec<_> = specs
            .iter()
            .map(|spec| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "child_publisher",
                        "--test-threads=1",
                    ])
                    .env(CHILD, spec)
                    .stdout(std::process::Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for mut child in children {
            assert!(child.wait().unwrap().success());
        }
        assert!(
            root.join("store.json").is_file(),
            "round {round}: the root was left unmarked"
        );
        assert!(published(&folder, &Ask::Any).is_ok());
    }
}

#[test]
fn reset_refuses_a_root_whose_store_json_is_not_the_marker_and_removes_nothing() {
    let root = common::fresh("foreign_marker");
    std::fs::create_dir_all(root.join("builds/user")).unwrap();
    std::fs::write(root.join("builds/user/f"), b"theirs").unwrap();
    std::fs::write(root.join("store.json"), br#"{"mine":1}"#).unwrap();
    let before = listing(&root);
    let why = reset(&root).expect_err("refused");
    assert_eq!(why.kind, Kind::BadRequest);
    assert_eq!(
        why.message,
        format!(
            "{} holds a store.json this library did not write, so it is not a store this library wrote and nothing was removed; delete an old cache folder by hand",
            root.display()
        )
    );
    assert_eq!(listing(&root), before);
}

#[test]
fn a_clean_root_that_holds_a_foreign_store_json_is_used_and_its_file_is_kept() {
    let root = common::fresh("foreign_marker_clean");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(root.join("store.json"), br#"{"mine":1}"#).unwrap();
    publish(&inputs(&work), &root).unwrap();
    assert_eq!(
        std::fs::read(root.join("store.json")).unwrap(),
        br#"{"mine":1}"#
    );
    let before = listing(&root);
    assert_eq!(reset(&root).expect_err("refused").kind, Kind::BadRequest);
    assert_eq!(listing(&root), before);
}

#[cfg(unix)]
#[test]
fn a_first_publish_that_cannot_make_its_folder_leaves_the_root_marked() {
    let root = common::fresh("failed_first");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    std::os::unix::fs::symlink(root.join("nowhere/deeper"), root.join("builds")).unwrap();
    assert!(publish(&inputs(&work), &root).is_err());
    assert_eq!(
        std::fs::read_to_string(root.join("store.json")).unwrap(),
        r#"{"format":"aerie-store","version":1}"#,
        "a publish without a build took its marker back"
    );
}

#[test]
fn two_writers_at_once_one_failing_and_one_making_a_folder_end_under_a_marked_root() {
    for round in 0..300 {
        let root = common::fresh(&format!("two_writers_{round}"));
        let layout = Layout::new(&root);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let failing = scope.spawn(|| {
                start.wait();
                layout.marking(|| Err::<(), _>(Refusal::bad_request("no build")))
            });
            let making = scope.spawn(|| {
                start.wait();
                layout.marking(|| {
                    std::fs::create_dir_all(layout.units()).map_err(|e| Refusal::io("units", &e))
                })
            });
            failing.join().unwrap().unwrap_err();
            making.join().unwrap().unwrap();
        });
        assert!(
            root.join("store.json").is_file(),
            "round {round}: the root holds a folder of the layout and no marker"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_link_named_store_json_is_refused_by_name_and_never_written_through() {
    for dangling in [true, false] {
        let root = common::fresh(&format!("linked_marker_{dangling}"));
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let target = root.join("elsewhere.json");
        if !dangling {
            std::fs::write(&target, b"theirs").unwrap();
        }
        std::os::unix::fs::symlink(&target, root.join("store.json")).unwrap();
        let why = publish(&inputs(&work), &root).expect_err("a linked marker is refused");
        assert_eq!(why.kind, Kind::BadRequest, "dangling {dangling}");
        assert!(
            why.message.contains("store.json is a link"),
            "{}",
            why.message
        );
        assert_eq!(target.exists(), !dangling, "the link's target was created");
        if !dangling {
            assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
        }
        assert!(!root.join("builds").exists(), "a folder was made under it");
        assert_eq!(reset(&root).expect_err("refused").kind, Kind::BadRequest);
        // a link to a file that holds the marker's own text is still not this library's marker
        std::fs::write(&target, r#"{"format":"aerie-store","version":1}"#).unwrap();
        std::fs::create_dir_all(root.join("units")).unwrap();
        assert_eq!(reset(&root).expect_err("refused").kind, Kind::BadRequest);
        assert!(
            root.join("units").exists(),
            "a reset removed a folder under a linked marker"
        );
    }
}

// ---- a work folder holds many builds ----

/// The inputs of the build of `key` that states the units `names` (the first loads the library), for a work folder or a store.
fn inputs_of(work: &Path, key: &str, names: &[&str], role: &str) -> String {
    inputs(work)
        .replace(&"c3".repeat(32), key)
        .replace(r#""where":"store""#, &format!(r#""where":"{role}""#))
        .replace(r#""name":"k_1""#, &format!(r#""name":"{}""#, names[1]))
        .replace(r#""name":"k""#, &format!(r#""name":"{}""#, names[0]))
        .replace(r#""unit":"k""#, &format!(r#""unit":"{}""#, names[0]))
}

/// A work folder under a fresh root and the scratch folder of the files a publish reads.
fn work_folder(tag: &str) -> (common::Scratch, PathBuf, PathBuf) {
    let root = common::fresh(tag);
    let work = root.join("files");
    std::fs::create_dir_all(&work).unwrap();
    let folder = root.join("mine");
    (root, folder, work)
}

/// The unit key a name entry of `folder` states for `unit`, read through `published`.
fn key_of(folder: &Path, unit: &str) -> String {
    let answer = published(folder, &Ask::Unit(unit.to_string())).unwrap();
    BuildRecord::from_json(&answer).unwrap().key
}

#[test]
fn two_builds_of_different_keys_published_into_one_work_folder_both_read_back_by_key() {
    let (_root, folder, work) = work_folder("many_keys");
    let (a, b) = ("a1".repeat(32), "b2".repeat(32));
    let first = publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let second = publish(
        &inputs_of(&work, &b, &["beta", "beta_1"], "folder"),
        &folder,
    )
    .unwrap();
    assert_eq!(published(&folder, &Ask::Key(a.clone())).unwrap(), first);
    assert_eq!(published(&folder, &Ask::Key(b.clone())).unwrap(), second);
    let place = |key: &str| folder.join("builds").join(key);
    assert!(
        place(&a).join("published.json").is_file() && place(&b).join("published.json").is_file()
    );
    let absent = published(&folder, &Ask::Key("e5".repeat(32))).unwrap();
    assert_eq!(absent, r#"{"place":null}"#);
}

#[test]
fn a_work_folder_holding_two_builds_answers_each_unit_name_from_the_build_that_last_published_it() {
    let (_root, folder, work) = work_folder("last_name");
    let (a, b) = ("a1".repeat(32), "b2".repeat(32));
    publish(
        &inputs_of(&work, &a, &["alpha", "shared"], "folder"),
        &folder,
    )
    .unwrap();
    publish(
        &inputs_of(&work, &b, &["beta", "shared"], "folder"),
        &folder,
    )
    .unwrap();
    assert_eq!(key_of(&folder, "alpha"), a);
    assert_eq!(key_of(&folder, "beta"), b);
    assert_eq!(
        key_of(&folder, "shared"),
        b,
        "the later build takes the name"
    );
    // the older build is kept, readable by its key and its place
    assert!(published(&folder, &Ask::Key(a)).unwrap().contains("alpha"));
}

#[test]
fn a_repeat_publish_of_an_older_build_re_points_its_unit_names_and_writes_no_build_file() {
    let (_root, folder, work) = work_folder("repeat");
    let (a, b) = ("a1".repeat(32), "b2".repeat(32));
    let older = inputs_of(&work, &a, &["alpha", "shared"], "folder");
    publish(&older, &folder).unwrap();
    publish(
        &inputs_of(&work, &b, &["beta", "shared"], "folder"),
        &folder,
    )
    .unwrap();
    let before = listing(&folder.join("builds").join(&a));
    publish(&older, &folder).unwrap();
    assert_eq!(key_of(&folder, "shared"), a);
    assert_eq!(listing(&folder.join("builds").join(&a)), before);
    assert_eq!(
        names(&folder.join("builds")).len(),
        2,
        "no third place and no private folder"
    );
}

#[test]
fn a_read_naming_no_build_of_a_folder_holding_two_builds_is_refused_naming_their_units() {
    let (_root, folder, work) = work_folder("ambiguous");
    publish(
        &inputs_of(&work, &"a1".repeat(32), &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    publish(
        &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "folder"),
        &folder,
    )
    .unwrap();
    let why = published(&folder, &Ask::Any).expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    assert_eq!(
        why.message,
        format!(
            "{}: holds 2 builds (alpha, alpha_1, beta, beta_1); name the kernel to load or read a build's place",
            folder.display()
        )
    );
    let why = published(&folder, &Ask::Unit("gamma".into())).expect_err("refused");
    assert_eq!(
        why.message,
        format!(
            "{}: holds no build of 'gamma' (built: alpha, alpha_1, beta, beta_1)",
            folder.display()
        )
    );
}

#[test]
fn unit_names_differing_only_in_case_keep_separate_entries() {
    let (_root, folder, work) = work_folder("case");
    let (a, b) = ("a1".repeat(32), "b2".repeat(32));
    publish(
        &inputs_of(&work, &a, &["Gather", "Gather_1"], "folder"),
        &folder,
    )
    .unwrap();
    publish(
        &inputs_of(&work, &b, &["gather", "gather_1"], "folder"),
        &folder,
    )
    .unwrap();
    assert_eq!(key_of(&folder, "Gather"), a);
    assert_eq!(key_of(&folder, "gather"), b);
}

#[test]
fn a_builds_place_given_as_a_work_folder_is_refused_by_name_and_nothing_is_written() {
    let (_root, folder, work) = work_folder("place_as_folder");
    let a = "a1".repeat(32);
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let place = folder.join("builds").join(&a);
    let before = listing(&place);
    let why = publish(
        &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "folder"),
        &place,
    )
    .expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    assert_eq!(
        why.message,
        format!(
            "{} is the place of the build {a}; build into the work folder, not into a build's place",
            place.display()
        )
    );
    assert_eq!(listing(&place), before);
    assert!(!place.join("builds").exists() && !place.join("names").exists());
}

#[test]
fn a_name_entry_this_library_did_not_write_is_refused_and_left_as_it_was() {
    let (_root, folder, work) = work_folder("foreign_entry");
    let a = "a1".repeat(32);
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let entry = folder.join("names").join(codec::sha256::hex(b"beta"));
    std::fs::write(&entry, b"mine").unwrap();
    let before = listing(&folder);
    let why = publish(
        &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "folder"),
        &folder,
    )
    .expect_err("refused");
    assert_eq!(
        why.message,
        format!(
            "{}: is not a name entry this library wrote; nothing was read or written",
            entry.display()
        )
    );
    assert_eq!(
        listing(&folder),
        before,
        "no place and no entry was written"
    );
    let why = published(&folder, &Ask::Unit("beta".into())).expect_err("refused");
    assert!(why
        .message
        .contains("is not a name entry this library wrote"));
    assert_eq!(std::fs::read(&entry).unwrap(), b"mine");
}

#[test]
fn a_publish_into_a_work_folder_writes_no_store_marker() {
    let (_root, folder, work) = work_folder("no_marker");
    publish(
        &inputs_of(&work, &"a1".repeat(32), &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    assert!(!folder.join("store.json").exists());
    let why = reset(&folder).expect_err("a work folder is not a store");
    assert!(
        why.message.contains("holds no store.json"),
        "{}",
        why.message
    );
    assert!(folder.join("builds").is_dir() && folder.join("names").is_dir());
}

/// Set in a child process: the inputs of a publish into a work folder and the folder, one per line.
const NAMES_CHILD: &str = "AERIE_RECORD_NAMES_CHILD";

#[test]
#[ignore = "the child publisher of two_processes_publishing_different_keys_that_share_a_unit_name"]
fn names_child_publisher() {
    let Ok(spec) = std::env::var(NAMES_CHILD) else {
        return;
    };
    let mut lines = spec.lines();
    let (inputs, folder, barrier) = (
        lines.next().unwrap(),
        lines.next().unwrap(),
        Path::new(lines.next().unwrap()),
    );
    // both children start their publish together: each says it is ready and waits for the other
    std::fs::write(barrier.join(format!("ready_{}", std::process::id())), b"").unwrap();
    let start = std::time::Instant::now();
    while std::fs::read_dir(barrier).unwrap().count() < 2 {
        assert!(
            start.elapsed().as_secs() < 30,
            "the other publisher never came"
        );
        std::thread::yield_now();
    }
    publish(&std::fs::read_to_string(inputs).unwrap(), Path::new(folder)).unwrap();
}

#[test]
fn two_processes_publishing_different_keys_that_share_a_unit_name_leave_two_whole_places_and_one_whole_entry(
) {
    let (_root, folder, work) = work_folder("names_race");
    let keys = ["a1".repeat(32), "b2".repeat(32)];
    for round in 0..4 {
        let _ = std::fs::remove_dir_all(&folder);
        let gate = work.join(format!("gate{round}"));
        std::fs::create_dir_all(&gate).unwrap();
        let specs: Vec<String> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| {
                let file = work.join(format!("inputs{i}.json"));
                let own = ["alpha", "beta"][i];
                std::fs::write(&file, inputs_of(&work, key, &[own, "shared"], "folder")).unwrap();
                format!(
                    "{}\n{}\n{}",
                    file.display(),
                    folder.display(),
                    gate.display()
                )
            })
            .collect();
        let children: Vec<_> = specs
            .iter()
            .map(|spec| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "names_child_publisher",
                        "--test-threads=1",
                    ])
                    .env(NAMES_CHILD, spec)
                    .stdout(std::process::Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for mut child in children {
            assert!(child.wait().unwrap().success(), "round {round}");
        }
        for key in &keys {
            assert!(published(&folder, &Ask::Key(key.clone()))
                .unwrap()
                .contains("place"));
        }
        let shared = key_of(&folder, "shared");
        assert!(
            keys.contains(&shared),
            "the entry names one whole build: {shared}"
        );
        let mut left = names(&folder.join("builds"));
        left.sort();
        assert_eq!(left.len(), 2, "no private folder is left: {left:?}");
        assert!(names(&folder.join("names"))
            .iter()
            .all(|n| !n.starts_with('.')));
    }
}

// ---- what the store accepts as its own entry, in either role ----

#[test]
fn a_store_publish_into_a_builds_place_is_refused_and_writes_nothing() {
    let (_root, folder, work) = work_folder("store_into_place");
    let a = "a1".repeat(32);
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let place = folder.join("builds").join(&a);
    let before = listing(&place);
    let why = publish(
        &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "store"),
        &place,
    )
    .expect_err("refused");
    assert!(
        why.message.contains("is the place of the build"),
        "{}",
        why.message
    );
    assert_eq!(listing(&place), before);
    assert!(!place.join("store.json").exists());
}

type Make = fn(&Path, &Path, &str);

/// The work folder with the build of `a1..` and the name entry of `beta` replaced by `make`, which gets the entry's path.
fn with_entry(
    tag: &str,
    make: impl Fn(&Path, &Path),
) -> (common::Scratch, PathBuf, PathBuf, PathBuf) {
    let (root, folder, work) = work_folder(tag);
    publish(
        &inputs_of(&work, &"a1".repeat(32), &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let entry = folder.join("names").join(codec::sha256::hex(b"beta"));
    make(&entry, &root);
    (root, folder, work, entry)
}

#[test]
fn a_name_entry_that_is_a_link_or_a_folder_is_foreign_refused_and_never_followed_or_replaced() {
    let valid = r#"{"unit":"beta","key":"c3c3"}"#;
    let makes: [(&str, Make); 2] = [
        ("link", |entry, root, text| {
            let target = root.join("theirs.json");
            std::fs::write(&target, text).unwrap();
            std::os::unix::fs::symlink(&target, entry).unwrap();
        }),
        ("folder", |entry, _, _| std::fs::create_dir(entry).unwrap()),
    ];
    for (case, make) in makes {
        let (_root, folder, work, entry) =
            with_entry(&format!("entry_{case}"), |e, r| make(e, r, valid));
        let before = listing(&folder);
        let why = publish(
            &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "folder"),
            &folder,
        )
        .expect_err("refused");
        assert_eq!(
            why.message,
            format!(
                "{}: is not a name entry this library wrote; nothing was read or written",
                entry.display()
            ),
            "{case}"
        );
        assert_eq!(listing(&folder), before, "{case}: nothing was written");
        let why = published(&folder, &Ask::Unit("beta".into())).expect_err("refused");
        assert!(
            why.message
                .contains("is not a name entry this library wrote"),
            "{case}"
        );
        let kept = std::fs::symlink_metadata(&entry).unwrap().file_type();
        assert!(
            kept.is_symlink() == (case == "link") && kept.is_dir() == (case == "folder"),
            "{case}"
        );
    }
}

#[test]
fn a_leftover_of_a_killed_publish_is_never_a_build_and_never_stops_a_later_publish() {
    let (_root, folder, work) = work_folder("leftover");
    let a = "a1".repeat(32);
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let builds = folder.join("builds");
    for name in [format!(".{a}.99.0.part"), format!(".{a}.99.1.damaged")] {
        std::fs::create_dir(builds.join(&name)).unwrap();
        std::fs::copy(
            builds.join(&a).join("published.json"),
            builds.join(&name).join("published.json"),
        )
        .unwrap();
    }
    let read = published(&folder, &Ask::Any).unwrap();
    assert!(
        read.contains(&format!(r#""key":"{a}""#)),
        "one build, not two: {read}"
    );
    publish(
        &inputs_of(&work, &"b2".repeat(32), &["beta", "beta_1"], "folder"),
        &folder,
    )
    .unwrap();
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    let why = published(&folder, &Ask::Any).expect_err("two builds");
    assert!(why.message.contains("holds 2 builds"), "{}", why.message);
    assert!(
        builds.join(format!(".{a}.99.0.part")).exists(),
        "a work folder is the user's: nothing is removed"
    );
}

#[test]
fn a_name_entry_pointing_at_a_deleted_build_is_refused_as_no_build_of_the_unit() {
    let (_root, folder, work) = work_folder("gone");
    let a = "a1".repeat(32);
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    std::fs::remove_dir_all(folder.join("builds").join(&a)).unwrap();
    let why = published(&folder, &Ask::Unit("alpha".into())).expect_err("refused");
    assert_eq!(
        why.message,
        format!(
            "{}: holds no build of 'alpha' (built: none)",
            folder.display()
        )
    );
}

#[test]
fn the_place_answered_is_absolute_whatever_the_root_was() {
    struct Gone(PathBuf);
    impl Drop for Gone {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let relative = PathBuf::from(format!("aerie_relative_{}", std::process::id()));
    let _gone = Gone(relative.clone());
    let work = common::fresh("relative");
    let answer = publish(
        &inputs_of(&work, &"a1".repeat(32), &["alpha", "alpha_1"], "folder"),
        &relative,
    )
    .unwrap();
    let place = parse(&answer)
        .unwrap()
        .get("place")
        .and_then(J::str)
        .unwrap()
        .to_string();
    assert!(Path::new(&place).is_absolute(), "{place}");
    let read = published(&relative, &Ask::Key("a1".repeat(32))).unwrap();
    assert_eq!(
        parse(&read).unwrap().get("place").and_then(J::str),
        Some(place.as_str())
    );
}

#[test]
fn an_ask_with_an_unknown_member_or_a_member_of_the_wrong_type_is_refused_naming_it() {
    for (text, member) in [
        (r#"{"Unit":"beta"}"#, "Unit"),
        (r#"{"key":"a","extra":1}"#, "extra"),
        (r#"{"key":3}"#, "key"),
        (r#"{"unit":["x"]}"#, "unit"),
    ] {
        let why = Ask::of(text).expect_err(text);
        assert_eq!(why.kind, Kind::BadRequest);
        assert!(
            why.message.contains(&format!("'{member}'")),
            "{text}: {}",
            why.message
        );
    }
    assert!(Ask::of("").is_err(), "an empty text is no ask");
    assert_eq!(Ask::of("{}").unwrap(), Ask::Any);
}

#[test]
fn a_unit_name_that_is_not_a_plain_name_is_refused_by_name_before_anything_is_written() {
    for bad in ["../../escape", "a/b", ".hidden", ""] {
        let (_root, folder, work) = work_folder("bad_unit");
        let why = publish(
            &inputs_of(&work, &"a1".repeat(32), &[bad, "ok_1"], "folder"),
            &folder,
        );
        let why = why.expect_err(bad);
        assert_eq!(why.kind, Kind::BadRequest, "{bad}");
        assert!(
            why.message.contains("is not a plain file name"),
            "{bad}: {}",
            why.message
        );
        assert!(!folder.exists(), "{bad}: nothing was written");
    }
}

#[test]
fn a_damaged_place_of_the_key_published_is_replaced_in_a_work_folder_and_nothing_else_changes() {
    let (_root, folder, work) = work_folder("damaged_folder");
    let (a, b) = ("a1".repeat(32), "b2".repeat(32));
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    publish(
        &inputs_of(&work, &b, &["beta", "beta_1"], "folder"),
        &folder,
    )
    .unwrap();
    let others = |f: &Path| {
        (
            listing(&f.join("builds").join(&b)),
            listing(&f.join("names")),
        )
    };
    let before = others(&folder);
    let source = folder.join("builds").join(&a).join("k.c");
    std::fs::write(&source, b"edited by the user").unwrap();
    assert!(
        published(&folder, &Ask::Key(a.clone())).is_err(),
        "the edit is seen"
    );
    publish(
        &inputs_of(&work, &a, &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    assert!(published(&folder, &Ask::Key(a.clone()))
        .unwrap()
        .contains(&a));
    assert_eq!(
        std::fs::read(&source).unwrap(),
        b"int k(void) { return 0; }"
    );
    assert_eq!(
        others(&folder),
        before,
        "no other place and no name entry changed"
    );
}

/// The record's `targets` member of the unit `unit` in the published answer `text`.
fn built_of(text: &str, unit: &str, target: &str) -> J {
    let answer = parse(text).unwrap();
    let units = answer.get("units").unwrap().arr().to_vec();
    let found = units
        .iter()
        .find(|u| u.get("name").and_then(J::str) == Some(unit))
        .unwrap();
    found
        .get("description")
        .unwrap()
        .get("targets")
        .unwrap()
        .get(target)
        .unwrap()
        .clone()
}

#[test]
fn a_published_record_keeps_each_build_calls_seconds_and_the_compilers_complaint_but_not_its_command(
) {
    let (_root, folder, work) = work_folder("seconds");
    let answer = publish(
        &inputs_of(&work, &"a1".repeat(32), &["alpha", "alpha_1"], "folder"),
        &folder,
    )
    .unwrap();
    for read in [answer.clone(), published(&folder, &Ask::Any).unwrap()] {
        let host = built_of(&read, "alpha", "host");
        assert_eq!(host.get("seconds").map(emit).as_deref(), Some("0.5"));
        assert_eq!(
            host.get("complaint").and_then(J::str),
            Some("k.c:1:5: warning: unused variable\nnote: here")
        );
        assert!(
            host.get("report").is_none() && !emit(&host).contains("/machine/cc"),
            "no command in the record"
        );
    }
}

#[test]
fn two_publishes_of_one_key_with_different_seconds_keep_the_first_place_and_answer_its_seconds() {
    let (_root, folder, work) = work_folder("seconds_twice");
    let key = "a1".repeat(32);
    let first = inputs_of(&work, &key, &["alpha", "alpha_1"], "folder");
    let slower = first.replace(r#""seconds":0.5"#, r#""seconds":9.5"#);
    assert_ne!(first, slower);
    assert_eq!(
        parse(&first).unwrap().get("key"),
        parse(&slower).unwrap().get("key")
    );
    let kept = publish(&first, &folder).unwrap();
    let again = publish(&slower, &folder).unwrap();
    assert_eq!(again, kept, "the place of the key answers its own build");
    let host = built_of(&again, "alpha", "host");
    assert_eq!(host.get("seconds").map(emit).as_deref(), Some("0.5"));
}

/// The inputs of `inputs` where the first `count` targets stated in them (the first unit's, in the order of its targets) state
/// the fact `image`, as the target of a library that makes an image of a unit does.
fn inputs_with_images(work: &Path, count: usize) -> String {
    inputs(work).replacen(
        r#""facts":{"compiler":"cc 1","image_size":4096}"#,
        r#""facts":{"compiler":"cc 1","image":"k_image","image_size":4096}"#,
        count,
    )
}

/// A published build whose unit `k` has an image: the root, the folder and the answer.
fn one_build_with_image(tag: &str) -> (common::Scratch, PathBuf, String) {
    let root = common::fresh(tag);
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    let answer = publish(&inputs_with_images(&work, 1), &root).unwrap();
    (root, folder, answer)
}

/// The members of the unit `name` in the record text `answer`.
fn unit_of(answer: &str, name: &str) -> J {
    let record = parse(answer).unwrap();
    // the answer wraps the record's text only through the place; the record is read from the place
    let text = std::fs::read_to_string(
        Path::new(record.get("place").and_then(J::str).unwrap()).join("published.json"),
    )
    .unwrap();
    parse(&text)
        .unwrap()
        .get("units")
        .unwrap()
        .arr()
        .iter()
        .find(|u| u.get("name").and_then(J::str) == Some(name))
        .unwrap()
        .clone()
}

#[test]
fn a_unit_whose_target_makes_an_image_publishes_the_image_and_names_it() {
    let (_root, folder, answer) = one_build_with_image("image");
    assert_eq!(
        names(&folder),
        [
            "bundle.so",
            "k.c",
            "k.img",
            "k.img.src",
            "k.so",
            "published.json"
        ]
    );
    let unit = unit_of(&answer, "k");
    assert_eq!(unit.get("image_file").and_then(J::str), Some("k.img"));
    assert!(
        unit_of(&answer, "k_1").get("image_file").is_none(),
        "a unit with no image states none"
    );
    let record = BuildRecord::from_json(&answer).unwrap();
    assert!(record
        .files
        .contains(&("k.img".to_string(), codec::sha256::hex(b"image"))));
    assert_eq!(std::fs::read(folder.join("k.img")).unwrap(), b"image");
    assert_eq!(published(&folder, &Ask::Any).unwrap(), answer);
}

#[test]
fn a_changed_image_is_refused_by_name() {
    let (_root, folder, _) = one_build_with_image("image_cut");
    std::fs::write(folder.join("k.img"), b"other").unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: k.img does not match its digest; build again",
            folder.display()
        )
    );
}

#[test]
fn a_build_with_no_target_that_makes_an_image_states_no_image_file() {
    let (_root, folder, answer) = one_build("no_image");
    assert!(!answer.contains("image_file"));
    let text = std::fs::read_to_string(folder.join("published.json")).unwrap();
    assert!(!text.contains("image_file"));
    assert!(!names(&folder).contains(&"k.img".to_string()));
}

#[test]
fn a_unit_with_two_targets_that_make_images_is_refused_by_name_and_nothing_is_written() {
    let root = common::fresh("two_images");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let why = publish(&inputs_with_images(&work, 2), &root).expect_err("refused");
    assert_eq!(
        why.message,
        "the unit 'k' has two images, 'k.o' and 'k.img'"
    );
    assert!(!Layout::new(&root).build(&"c3".repeat(32)).exists());
}

#[test]
fn a_record_naming_an_image_file_it_does_not_hold_or_of_another_kind_is_refused() {
    let (_root, folder, _) = one_build_with_image("image_record");
    let text = std::fs::read_to_string(folder.join("published.json")).unwrap();
    let missing = text.replace(r#""image_file":"k.img""#, r#""image_file":"gone.img""#);
    assert_eq!(
        BuildRecord::from_json(&missing).unwrap_err().message,
        "the build record's image_file 'gone.img' of unit 'k' is not among its files"
    );
    let number = text.replace(r#""image_file":"k.img""#, r#""image_file":1"#);
    assert_eq!(
        BuildRecord::from_json(&number).unwrap_err().message,
        "the build record's image_file is absent or of another kind"
    );
    let null = text.replace(r#""image_file":"k.img""#, r#""image_file":null"#);
    assert!(BuildRecord::from_json(&null).is_ok());
}

/// The record text of a published build (with an image where `image`), whose text `from` is spelled `to`.
fn record_with(image: bool, from: &str, to: &str) -> String {
    let (_root, folder, _) = if image {
        one_build_with_image("plain_record")
    } else {
        one_build("plain_record")
    };
    let text = std::fs::read_to_string(folder.join("published.json")).unwrap();
    assert!(text.contains(from), "the record states {from}");
    text.replace(from, to)
}

/// `name` as the refusals quote it: between single quotes, JSON-escaped.
fn quoted(name: &str) -> String {
    format!("'{}'", name.replace('\\', "\\\\"))
}

/// The names no file of a build may have: the folder's own, a parent's, a path, an absolute or a drive form, or empty.
const NOT_PLAIN: [&str; 8] = ["../x", "/tmp/x", "a/b", "..", "", "C:x", "a\\b", ".hidden"];

#[test]
fn a_record_whose_files_or_image_name_a_file_outside_the_folder_is_refused_naming_the_member_and_the_name(
) {
    for name in NOT_PLAIN {
        let json = name.replace('\\', "\\\\");
        let files = record_with(false, r#""k.c":"#, &format!("\"{json}\":"));
        assert_eq!(
            BuildRecord::from_json(&files).unwrap_err().message,
            format!(
                "the build record's files names {}, which is not a plain file name",
                quoted(name)
            ),
            "a files key {name:?}"
        );
        let image = record_with(
            true,
            r#""image_file":"k.img""#,
            &format!("\"image_file\":\"{json}\""),
        );
        assert_eq!(
            BuildRecord::from_json(&image).unwrap_err().message,
            format!(
                "the build record's image_file names {}, which is not a plain file name",
                quoted(name)
            ),
            "an image_file {name:?}"
        );
    }
}

#[test]
fn a_stored_build_whose_record_names_a_file_outside_its_folder_is_refused_and_that_file_is_not_hashed(
) {
    let (root, folder, _) = one_build("outside");
    // the file outside holds what the record's digest asks for, so a reader that opens it would accept the record
    std::fs::write(root.join("outside.c"), b"int k(void) { return 0; }").unwrap();
    let text = std::fs::read_to_string(folder.join("published.json")).unwrap();
    let planted = text.replace(r#""k.c":"#, r#""../../outside.c":"#);
    std::fs::write(folder.join("published.json"), planted).unwrap();
    assert!(
        refusal(&folder).contains("names '../../outside.c', which is not a plain file name"),
        "{}",
        refusal(&folder)
    );
}

#[test]
fn a_publish_whose_source_is_not_a_plain_file_name_is_refused_by_name_and_writes_nothing() {
    for name in ["../k.c", "/etc/k.c", ".k.c", "a\\k.c", "C:k.c"] {
        let root = common::fresh("source_name");
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let json = name.replace('\\', "\\\\");
        let text = inputs(&work).replace(r#""k.c""#, &format!("\"{json}\""));
        let why = publish(&text, &root).expect_err("refused");
        assert_eq!(
            why.message,
            format!("the source name {} is not a plain file name", quoted(name))
        );
        assert!(!Layout::new(&root).build(&"c3".repeat(32)).exists());
    }
}

//! The store: a published build reads back what was written, two publishers of one key leave one build, a file cut short
//! is refused by name, and a reset leaves no folder of the layout.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use aerie_record::json::emit;
use aerie_record::refusal::{Kind, Refusal};
use aerie_record::store::{publish, published, reset, BuildRecord, Layout};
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
                ("figures".into(), parse(r#"{"seconds":0.5}"#).unwrap()),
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
    let answer = publish(&inputs(&work), &folder).unwrap();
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
    let why = published(folder).expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    why.message
}

#[test]
fn a_published_build_reads_back_what_it_writes() {
    let (_root, folder, answer) = one_build("readback");
    assert_eq!(published(&folder).unwrap(), answer);
    assert_eq!(BuildRecord::from_json(&answer).unwrap().to_json(), answer);
    assert_eq!(
        std::fs::read_to_string(folder.join("published.json")).unwrap(),
        answer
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
    assert_eq!(
        publish(&inputs(&root.join("work")), &folder).unwrap(),
        answer
    );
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
fn a_publish_into_a_folder_holding_another_build_is_refused_by_both_keys_and_writes_nothing() {
    let (root, folder, answer) = one_build("other_key");
    let other = "d4".repeat(32);
    let draft = inputs(&root.join("work")).replace(&"c3".repeat(32), &other);
    let why = publish(&draft, &folder).expect_err("refused");
    assert_eq!(why.kind, Kind::Io);
    assert_eq!(
        why.message,
        format!(
            "{}: holds the build {}, not {other}; publish into another folder",
            folder.display(),
            "c3".repeat(32)
        )
    );
    assert_eq!(published(&folder).unwrap(), answer);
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
                        publish(t, &folder).unwrap()
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(
            answers[0], answers[1],
            "both writers answer the one build present"
        );
        assert_eq!(published(&folder).unwrap(), answers[0]);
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
fn a_build_record_cut_short_or_absent_is_refused_by_name() {
    let (_root, folder, answer) = one_build("record");
    std::fs::write(folder.join("published.json"), &answer[..answer.len() / 2]).unwrap();
    assert_eq!(
        refusal(&folder),
        format!(
            "{}: published.json is not a build record; build again",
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
    assert_eq!(
        publish(&inputs(&root.join("work")), &folder).unwrap(),
        answer
    );
    assert_eq!(published(&folder).unwrap(), answer);
    assert_eq!(names(folder.parent().unwrap()).len(), 1);
}

#[test]
fn a_publish_into_a_folder_that_holds_other_files_is_refused() {
    let root = common::fresh("occupied");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let folder = root.join("mine");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("notes.txt"), b"keep").unwrap();
    let why = publish(&inputs(&work), &folder).expect_err("refused");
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
    let why = publish(&inputs(&work), &folder).expect_err("refused");
    assert_eq!(
        (why.kind, why.message),
        (Kind::Io, foreign(&folder, "a.txt"))
    );
    assert_eq!(listing(&folder), before);
    std::fs::remove_file(folder.join("a.txt")).unwrap();
    let why = publish(&inputs(&work), &folder).expect_err("refused");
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
        let why = publish(text, &folder).expect_err("refused");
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
    assert_eq!(
        publish(&inputs(&root.join("work")), &folder).unwrap(),
        answer
    );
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
    let (inputs, folder) = spec.split_once('\n').unwrap();
    let answer = publish(&std::fs::read_to_string(inputs).unwrap(), Path::new(folder)).unwrap();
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
            format!(
                "{}\n{}",
                work.join("inputs.json").display(),
                folder.display()
            )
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
        assert_eq!(published(&folder).unwrap(), answers[0]);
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
    let why = publish(&inputs(&root.join("work")), &folder).expect_err("refused");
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
    publish(&inputs(&work), &folder).expect_err("refused");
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
    publish(&inputs(&work), &folder).unwrap();
    assert!(published(&folder).is_ok());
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
    let second = Layout::new(&root).build(&"d4".repeat(32));
    let again = inputs(&work).replace(&"c3".repeat(32), &"d4".repeat(32));
    publish(&again, &second).unwrap();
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
                format!(
                    "{}\n{}",
                    work.join("inputs.json").display(),
                    folder.display()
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
        assert!(published(&folder).is_ok());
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
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    publish(&inputs(&work), &folder).unwrap();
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
    let folder = Layout::new(&root).build(&"c3".repeat(32));
    assert!(publish(&inputs(&work), &folder).is_err());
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
        let folder = Layout::new(&root).build(&"c3".repeat(32));
        let why = publish(&inputs(&work), &folder).expect_err("a linked marker is refused");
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

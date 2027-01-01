//! The identity over stated inputs: equal for two checkouts of the same files, moved by any stated file or word, unmoved by
//! anything outside the statement. Each test builds the checkouts it reads in a folder of its own under the system's temporary
//! folder.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A folder of its own for one fixture, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    /// A new empty folder.
    fn new() -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let folder = std::env::temp_dir().join(format!(
            "toolkit-inputs-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        Scratch(folder)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The files of the fixture checkouts, by path from the folder that holds them.
const FILES: &[(&str, &str)] = &[
    ("aerie/backends/x/Cargo.toml", "[package]\n"),
    ("aerie/backends/x/src/lib.rs", "//! x\n"),
    ("aerie/backends/x/facts/card.json", "{}\n"),
    ("aerie/backends/x/tests/row.rs", "// a test\n"),
    ("aerie/backends/x/target/release/out.bin", "built\n"),
    ("aerie/backends/x/.hidden", "editor state\n"),
    ("aerie/contract/aerie.h", "#define OB_ABI 14\n"),
    (
        "eagle/eagle/door/sources.txt",
        "# list\ncore Context.cpp\ndevice device/Device.cpp\nabsent device/Absent.cpp\nflags core -O2\n",
    ),
    ("eagle/eagle/door/Context.cpp", "int a;\n"),
    ("eagle/eagle/door/device/Device.cpp", "int b;\n"),
    ("eagle/eagle/door/device/Absent.cpp", "int c;\n"),
    ("eagle/eagle/door/eg_door.h", "#pragma once\n"),
    ("eagle/.git/HEAD", "ref: refs/heads/main\n"),
    ("raptor/target/release/libir.a", "archive bytes of one folder\n"),
];

/// The list the fixture library states.
const LIST: &str = "crate aerie/backends/x\nfile aerie/contract/aerie.h\ntree eagle eagle\nexcept eagle/eagle/door/device\n\
                    runtime core\nruntime absent\nbuilt raptor/target/release/libir.a \"cargo build --release\"\n";

/// The fixture checkouts written under a new folder.
fn checkouts() -> Scratch {
    let scratch = Scratch::new();
    for (path, text) in FILES {
        let file = scratch.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    }
    scratch
}

/// The fixture's statement with fixed words, as a build of profile `release` would read it.
fn stated() -> Stated {
    Stated {
        backend: "x".into(),
        lines: parse(LIST).unwrap(),
        words: vec![
            ("profile".into(), "release".into()),
            ("cxx".into(), "compiler 21".into()),
        ],
    }
}

/// Appends one comment line to `path` under `root`.
fn append(root: &Path, path: &str) {
    let file = root.join(path);
    let mut text = fs::read(&file).unwrap();
    // the comment form of the file's language: a list's `#`, else a C or Rust line comment
    let comment: &[u8] = if Path::new(path).extension().is_some_and(|e| e == "txt") {
        b"# one more line\n"
    } else {
        b"// one more line\n"
    };
    text.extend_from_slice(comment);
    fs::write(file, text).unwrap();
}

#[test]
fn the_identity_is_equal_in_two_folders() {
    let (one, two) = (checkouts(), checkouts());
    // the copies differ only where no input is: the build output and the checkout records
    fs::write(
        two.0.join("raptor/target/release/libir.a"),
        "archive bytes of another folder\n",
    )
    .unwrap();
    fs::write(two.0.join("eagle/.git/HEAD"), "ref: refs/heads/other\n").unwrap();
    let first = identity(&stated(), &one.0).unwrap();
    assert_eq!(first.len(), 64);
    assert!(first.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(first, identity(&stated(), &two.0).unwrap());
}

#[test]
fn a_file_appended_to_a_stated_input_changes_the_identity() {
    let scratch = checkouts();
    let before = identity(&stated(), &scratch.0).unwrap();
    // one file of each kind of line: a crate's source and its data, a file, a tree's header, a runtime source of a stated group
    for path in [
        "aerie/backends/x/src/lib.rs",
        "aerie/backends/x/facts/card.json",
        "aerie/contract/aerie.h",
        "eagle/eagle/door/eg_door.h",
        "eagle/eagle/door/device/Absent.cpp",
        "eagle/eagle/door/sources.txt",
    ] {
        let one = checkouts();
        append(&one.0, path);
        assert_ne!(
            identity(&stated(), &one.0).unwrap(),
            before,
            "{path} is a stated input"
        );
    }
}

#[test]
fn a_file_outside_the_stated_inputs_leaves_the_identity() {
    let scratch = checkouts();
    let before = identity(&stated(), &scratch.0).unwrap();
    for path in [
        "aerie/backends/x/tests/row.rs",
        "aerie/backends/x/target/release/out.bin",
        "aerie/backends/x/.hidden",
        "eagle/eagle/door/device/Device.cpp",
        "raptor/target/release/libir.a",
        "eagle/.git/HEAD",
    ] {
        append(&scratch.0, path);
        assert_eq!(
            identity(&stated(), &scratch.0).unwrap(),
            before,
            "{path} is not a stated input"
        );
    }
}

#[test]
fn a_changed_word_or_backend_changes_the_identity() {
    let scratch = checkouts();
    let before = identity(&stated(), &scratch.0).unwrap();
    let mut other = stated();
    other.words[1].1 = "compiler 22".into();
    assert_ne!(identity(&other, &scratch.0).unwrap(), before);
    let mut other = stated();
    other.backend = "y".into();
    assert_ne!(identity(&other, &scratch.0).unwrap(), before);
    let other = Stated {
        lines: parse(&LIST.replace("--release", "")).unwrap(),
        ..stated()
    };
    assert_ne!(
        identity(&other, &scratch.0).unwrap(),
        before,
        "the command of a built line is a word"
    );
}

#[test]
fn the_list_expands_to_each_file_once_in_path_order() {
    let scratch = checkouts();
    let mut doubled = stated();
    doubled
        .lines
        .push(Input::File("eagle/eagle/door/Context.cpp".into()));
    let found: Vec<String> = files(&doubled, &scratch.0).unwrap().into_keys().collect();
    assert_eq!(
        found,
        [
            "aerie/backends/x/Cargo.toml",
            "aerie/backends/x/facts/card.json",
            "aerie/backends/x/src/lib.rs",
            "aerie/contract/aerie.h",
            "eagle/eagle/door/Context.cpp",
            "eagle/eagle/door/device/Absent.cpp",
            "eagle/eagle/door/eg_door.h",
            "eagle/eagle/door/sources.txt",
        ]
    );
    assert_eq!(
        identity(&doubled, &scratch.0).unwrap(),
        identity(&stated(), &scratch.0).unwrap()
    );
}

#[test]
fn a_line_of_an_unknown_kind_or_shape_is_refused_by_name() {
    for bad in [
        "header aerie/x.h",
        "crate",
        "crate a b",
        "tree eagle",
        "runtime opencl",
        "built raptor/lib.a",
    ] {
        let why = parse(bad).unwrap_err().message;
        assert!(why.contains(bad), "{why}");
    }
    let parsed = parse("# a comment\n\nbuilt a/lib.a \"cargo build -p a\"\n").unwrap();
    assert_eq!(
        parsed,
        [Input::Built {
            path: "a/lib.a".into(),
            command: "cargo build -p a".into()
        }]
    );
}

#[test]
fn a_stated_path_that_does_not_exist_is_refused_by_name() {
    let scratch = checkouts();
    let list = scratch.0.join("aerie/backends/x/inputs.txt");
    fs::write(&list, format!("{LIST}crate aether/rs/missing\n")).unwrap();
    let why = read_stated(&list, &scratch.0).unwrap_err().message;
    assert!(why.contains("aether/rs/missing"), "{why}");
}

#[test]
fn the_abi_number_is_read_from_the_door_header() {
    let scratch = checkouts();
    assert_eq!(abi(&scratch.0).unwrap(), 14);
    fs::write(scratch.0.join("aerie/contract/aerie.h"), "// none\n").unwrap();
    assert!(abi(&scratch.0).unwrap_err().message.contains("OB_ABI"));
}

#[test]
fn a_tree_root_is_the_one_folder_its_name_states() {
    let root = Path::new("/checkouts");
    assert_eq!(
        tree_root(&stated(), root, "eagle").unwrap(),
        root.join("eagle")
    );
    let absent = tree_root(&stated(), root, "raptor").unwrap_err().message;
    assert!(absent.contains("tree raptor"), "{absent}");
    let mut twice = stated();
    twice.lines.extend(parse("tree eagle other\n").unwrap());
    let repeated = tree_root(&twice, root, "eagle").unwrap_err().message;
    assert!(repeated.contains("more than one line"), "{repeated}");
}

#[test]
fn an_env_line_states_a_variable_whose_value_is_a_word_or_names_that_find_a_tool() {
    assert_eq!(
        parse("env STATED_VARIABLE\nenv FIND_ONE PATH finds compiler\n").unwrap(),
        [
            Input::Env {
                names: vec!["STATED_VARIABLE".into()],
                finds: None
            },
            Input::Env {
                names: vec!["FIND_ONE".into(), "PATH".into()],
                finds: Some("compiler".into())
            }
        ]
    );
    for bad in [
        "env",
        "env finds compiler",
        "env A B",
        "env A finds",
        "env A finds b c",
    ] {
        assert!(
            parse(bad).unwrap_err().message.contains("inputs.txt"),
            "{bad}"
        );
    }
}

#[test]
fn the_version_of_a_found_tool_moves_the_identity_and_no_tool_has_its_own_word() {
    let scratch = checkouts();
    let tool = |version: &str| {
        let path = scratch.0.join(format!("tool-{version}"));
        fs::write(&path, format!("#!/bin/sh\necho 'release {version}'\n")).unwrap();
        std::process::Command::new("chmod")
            .arg("+x")
            .arg(&path)
            .status()
            .unwrap();
        tool_version(&path.display().to_string(), "--version").unwrap()
    };
    let with = |version: Option<String>, list: &str| {
        let mut stated = Stated {
            backend: "x".into(),
            lines: parse(list).unwrap(),
            words: vec![],
        };
        stated
            .finds_tool("compiler", version)
            .map(|()| identity(&stated, &scratch.0).unwrap())
    };
    let list = format!("{LIST}env FIND_ONE PATH finds compiler\n");
    let (one, two, none) = (
        with(Some(tool("12.4")), &list).unwrap(),
        with(Some(tool("12.6")), &list).unwrap(),
        with(None, &list).unwrap(),
    );
    assert_eq!(one, with(Some(tool("12.4")), &list).unwrap());
    assert!(one != two && one != none && two != none);
    // a library whose list does not say the names find that tool states no word for it
    assert!(with(None, LIST).unwrap_err().message.contains("compiler"));
}

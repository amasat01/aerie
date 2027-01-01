//! A number of a card moves the identity of the libraries that read it and no other: one cpu card number moves the cpu library (and
//! the cuda library, whose host code is compiled from the same host variant), never the embedded-c library; one number of the
//! cuda card moves the cuda library alone. The files are a copy of this tree beside links to its siblings, so the real inputs
//! of each backend are read and nothing of the tree under test is edited.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test fails by panicking"
)]

use std::fs;
use std::path::{Path, PathBuf};
use toolkit::inputs::{identity, parse, Stated};

/// The backends, in the order their identities are listed.
const BACKENDS: [&str; 3] = ["cpu", "cuda", "embedded_c"];

/// Copies the folder `from` to `to`, leaving out what a build or a checkout writes (`target`, `dist`, `build`, hidden entries).
fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let name = entry.file_name();
        let name_text = name.to_string_lossy();
        if name_text.starts_with('.') && name_text != ".cargo"
            || ["target", "dist", "build"].contains(&&*name_text)
        {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            copy_tree(&path, &to.join(&name));
        } else {
            fs::copy(&path, to.join(&name)).unwrap();
        }
    }
}

/// The checkouts a test reads: a copy of this tree named `aerie` and of `aether` and `eagle` (files a test touches), beside a
/// link to `raptor`.
fn checkouts(tag: &str) -> PathBuf {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let siblings = tree.join("..").canonicalize().unwrap();
    let root = std::env::temp_dir().join(format!("identity_moves_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    std::os::unix::fs::symlink(siblings.join("raptor"), root.join("raptor")).unwrap();
    for sibling in ["aether", "eagle"] {
        copy_tree(&siblings.join(sibling), &root.join(sibling));
    }
    copy_tree(&tree.canonicalize().unwrap(), &root.join("aerie"));
    root
}

/// The identity of each backend over the inputs its `inputs.txt` states, under `root`.
fn identities(root: &Path) -> Vec<String> {
    BACKENDS
        .iter()
        .map(|backend| {
            let text =
                fs::read_to_string(root.join(format!("aerie/backends/{backend}/inputs.txt")))
                    .unwrap();
            let stated = Stated {
                backend: (*backend).to_string(),
                lines: parse(&text).unwrap(),
                words: vec![],
            };
            identity(&stated, root).unwrap()
        })
        .collect()
}

/// Appends a line to the file `file` under `root`.
fn touch(root: &Path, file: &str) {
    use std::io::Write;
    let path = root.join(file);
    let mut open = fs::OpenOptions::new().append(true).open(&path).expect(file);
    writeln!(open, "touched").unwrap();
}

/// The first file under the folder `dir`, in name order.
fn first_file(dir: &Path) -> PathBuf {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    entries
        .iter()
        .find_map(|path| {
            if path.is_dir() {
                None
            } else {
                Some(path.clone())
            }
        })
        .unwrap_or_else(|| first_file(&entries[0]))
}

/// Changes the text `old` of the file `file` under `root` to `new`.
fn edit(root: &Path, file: &str, old: &str, new: &str) {
    let path = root.join(file);
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains(old), "{file} does not hold {old}");
    fs::write(path, text.replacen(old, new, 1)).unwrap();
}

#[test]
fn one_host_card_number_moves_the_identity_of_the_libraries_that_compile_host_code_and_no_other() {
    let root = checkouts("host");
    let before = identities(&root);
    edit(
        &root,
        "aerie/variants/host/host.json",
        "\"max_dim\": 32",
        "\"max_dim\": 33",
    );
    let after = identities(&root);
    assert_ne!(
        before[0], after[0],
        "the cpu identity missed a host card number"
    );
    assert_ne!(
        before[1], after[1],
        "the cuda identity missed a host card number"
    );
    assert_eq!(
        before[2], after[2],
        "the embedded-c identity moved with a host card number"
    );
    println!(
        "host number: cpu {} -> {}, cuda {} -> {}, embedded_c {} -> {}",
        &before[0][..8],
        &after[0][..8],
        &before[1][..8],
        &after[1][..8],
        &before[2][..8],
        &after[2][..8]
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn one_cuda_card_number_moves_the_cuda_identity_alone() {
    let root = checkouts("device");
    let before = identities(&root);
    edit(
        &root,
        "aerie/backends/cuda/facts/cuda.json",
        "\"team_max_dim\": 4096",
        "\"team_max_dim\": 2048",
    );
    let after = identities(&root);
    assert_eq!(
        before[0], after[0],
        "the cpu identity moved with a cuda card number"
    );
    assert_ne!(
        before[1], after[1],
        "the cuda identity missed a cuda card number"
    );
    assert_eq!(
        before[2], after[2],
        "the embedded-c identity moved with a cuda card number"
    );
    fs::remove_dir_all(&root).unwrap();
}

/// Which of the three libraries (cpu, cuda, embedded-c) each touched file moves: a file only the checkout holds for its own
/// reasons (docs, tests) moves none; a writer arm moves the library that compiles it; the writers' core moves all; the raise
/// component moves the one library that raises; a header of the trees moves the libraries that embed them.
#[test]
fn a_touched_file_moves_the_identity_of_exactly_the_libraries_built_from_it() {
    let root = checkouts("table");
    let docs = first_file(&root.join("aether/docs"))
        .strip_prefix(&root)
        .unwrap()
        .display()
        .to_string();
    let tests = first_file(&root.join("aether/tests"))
        .strip_prefix(&root)
        .unwrap()
        .display()
        .to_string();
    let eagle_docs = first_file(&root.join("eagle/docs"))
        .strip_prefix(&root)
        .unwrap()
        .display()
        .to_string();
    let rows: [(&str, &str, [bool; 3]); 10] = [
        ("aether docs", &docs, [false, false, false]),
        ("aether tests", &tests, [false, false, false]),
        (
            "aether changelog",
            "aether/CHANGELOG.md",
            [false, false, false],
        ),
        ("eagle docs", &eagle_docs, [false, false, false]),
        (
            "host writer arm",
            "aether/rs/writer_host/src/lib.rs",
            [true, false, false],
        ),
        (
            "device writer arm",
            "aether/rs/writer_device/src/lib.rs",
            [false, true, false],
        ),
        (
            "c writer arm",
            "aether/rs/writer_c/src/lib.rs",
            [false, false, true],
        ),
        (
            "writers' core",
            "aether/rs/writers/src/lib.rs",
            [true, true, true],
        ),
        (
            "raise component",
            "aether/rs/raise/src/request.rs",
            [true, false, false],
        ),
        (
            "aether header",
            "aether/aether/banded/Accum.h",
            [true, true, false],
        ),
    ];
    let mut wrong = vec![];
    for (what, file, moves) in rows {
        let before = identities(&root);
        touch(&root, file);
        let after = identities(&root);
        let moved: Vec<bool> = before.iter().zip(&after).map(|(a, b)| a != b).collect();
        if moved != moves {
            wrong.push(format!(
                "{what} ({file}): moved {moved:?}, wanted {moves:?}"
            ));
        }
        // the next row starts from the file as it was: the touch is one line
        let path = root.join(file);
        let text = fs::read_to_string(&path).unwrap();
        fs::write(path, text.strip_suffix("touched\n").unwrap()).unwrap();
    }
    fs::remove_dir_all(&root).unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

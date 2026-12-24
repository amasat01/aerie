//! For a build script: prunes the header trees a library embeds to the headers its compiles include, from the checkouts that sit
//! side by side. The entry headers are the `#include` lines of the sources of every aether and aerie crate the library's
//! `inputs.txt` states, and every header of the trace folder of aether (which the raise entry compiles); every header they reach by
//! `#include` is copied, whatever condition guards the line. The tree the raise entry links against is staged beside them.
use crate::inputs::{Input, Stated};
use crate::refusal::{Done, Refusal};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The folders a pruning wrote, each an include root of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pruned {
    /// The headers of the aether checkout the library's sources reach.
    pub aether: PathBuf,
    /// The headers of the eagle checkout the library's sources reach.
    pub eagle: PathBuf,
    /// The header folders and archives of the IR the raise links, in the layout of the raptor checkout; none for a library whose
    /// inputs state no `tree ir` line, which does not raise.
    pub ir: Option<PathBuf>,
}

/// The trace folder of aether, every header of which is an entry.
const RAISE_FOLDER: &str = "aether/aether/raise";
/// The archives of the IR tree, under the build folder of the raptor checkout.
const ARCHIVES: [&str; 2] = ["libraptor_ir.a", "libraptor_wings.a"];

/// The header names the text `text` includes, written as `#include <name>` or `#include "name"` (a quote escaped for a string
/// literal counts as a quote).
fn include_names(text: &str) -> Vec<String> {
    let text = text.replace("\\\"", "\"");
    let mut found = vec![];
    for (at, _) in text.match_indices('#') {
        let rest = text[at + 1..].trim_start_matches([' ', '\t']);
        let Some(rest) = rest.strip_prefix("include") else {
            continue;
        };
        let rest = rest.trim_start_matches([' ', '\t']);
        let Some(close) = rest.chars().next().and_then(|open| match open {
            '<' => Some('>'),
            '"' => Some('"'),
            _ => None,
        }) else {
            continue;
        };
        let name: String = rest[1..]
            .chars()
            .take_while(|c| *c != close && *c != '\n')
            .collect();
        if !name.is_empty() {
            found.push(name);
        }
    }
    found
}

/// Every file under `dir` whose name ends in `suffix`, in name order.
fn files_ending(dir: &Path, suffix: &str, out: &mut Vec<PathBuf>) -> Done<()> {
    let read = fs::read_dir(dir).map_err(|e| Refusal::io("cannot read", dir, &e))?;
    let mut entries: Vec<PathBuf> = read.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            files_ending(&path, suffix, out)?;
        } else if path.to_string_lossy().ends_with(suffix) {
            out.push(path);
        }
    }
    Ok(())
}

/// Copies the file `from` to `to`, making the folders of `to`.
fn copy_file(from: &Path, to: &Path) -> Done<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|e| Refusal::io("cannot make", parent, &e))?;
    }
    fs::copy(from, to)
        .map(|_| ())
        .map_err(|e| Refusal::io("cannot copy", from, &e))
}

/// The headers the sources of the aether and aerie crates of `stated` name, which lie in the checkouts under `root`.
fn entries(stated: &Stated, root: &Path) -> Done<BTreeSet<String>> {
    let mut sources = vec![];
    for input in &stated.lines {
        let Input::Crate(path) = input else {
            continue;
        };
        if !(path.starts_with("aether/") || path.starts_with("aerie/")) {
            continue;
        }
        let src = root.join(path).join("src");
        if !src.is_dir() {
            return Err(Refusal::bad(format!(
                "the crate {path} of the inputs of {} has no source folder {}",
                stated.backend,
                src.display()
            )));
        }
        files_ending(&src, ".rs", &mut sources)?;
    }
    let mut found = BTreeSet::new();
    for file in sources {
        println!("cargo:rerun-if-changed={}", file.display());
        let text = fs::read_to_string(&file).map_err(|e| Refusal::io("cannot read", &file, &e))?;
        found.extend(include_names(&text).into_iter().filter(|name| {
            ["aether/", "eagle/", "plugin/"]
                .iter()
                .any(|prefix| name.starts_with(prefix))
        }));
    }
    let raise = root.join(RAISE_FOLDER);
    if !raise.is_dir() {
        return Err(Refusal::bad(format!(
            "the trace headers folder {} does not exist",
            raise.display()
        )));
    }
    let mut headers = vec![];
    files_ending(&raise, ".h", &mut headers)?;
    for header in headers {
        if let Ok(relative) = header.strip_prefix(root.join("aether")) {
            found.insert(relative.to_string_lossy().into_owned());
        }
    }
    Ok(found)
}

/// Prunes the aether and eagle header trees the library of `stated` embeds into `out/aether` and `out/eagle`, and stages the IR
/// tree into `out/ir`: the folders of the `tree ir` lines (named in the raptor checkout) and the two archives the raise links,
/// from the built raptor checkout under `root`; a library that states no `tree ir` line stages none. Prints the `cargo:rerun-if-changed` line of each file it reads.
///
/// # Errors
/// Refuses a crate without a source folder, a header that neither checkout holds, an `ir` line outside the raptor checkout and
/// an archive that is not built, each by name.
pub fn prune(stated: &Stated, root: &Path, out: &Path) -> Done<Pruned> {
    let (aether, eagle) = (root.join("aether"), root.join("eagle"));
    let found = |relative: &str| -> Option<PathBuf> {
        [&aether, &eagle]
            .into_iter()
            .map(|checkout| checkout.join(relative))
            .find(|path| path.is_file())
    };
    let mut seen = BTreeSet::new();
    let mut queue: Vec<String> = entries(stated, root)?.into_iter().collect();
    while let Some(relative) = queue.pop() {
        if !seen.insert(relative.clone()) {
            continue;
        }
        let from = found(&relative).ok_or_else(|| {
            Refusal::bad(format!(
                "the header {relative} of {} is in neither the aether nor the eagle checkout",
                stated.backend
            ))
        })?;
        println!("cargo:rerun-if-changed={}", from.display());
        let kind = if from.starts_with(&aether) {
            "aether"
        } else {
            "eagle"
        };
        copy_file(&from, &out.join(kind).join(&relative))?;
        let text = fs::read_to_string(&from).map_err(|e| Refusal::io("cannot read", &from, &e))?;
        let folder = Path::new(&relative).parent().unwrap_or(Path::new(""));
        for name in include_names(&text) {
            if found(&name).is_some() {
                queue.push(name);
            } else {
                let beside = folder.join(&name).to_string_lossy().into_owned();
                if found(&beside).is_some() {
                    queue.push(beside);
                }
            }
        }
    }
    for kind in ["aether", "eagle"] {
        fs::create_dir_all(out.join(kind)).map_err(|e| Refusal::io("cannot make", out, &e))?;
    }
    let ir = stage_ir(stated, root, &out.join("ir"))?;
    Ok(Pruned {
        aether: out.join("aether"),
        eagle: out.join("eagle"),
        ir,
    })
}

/// Copies the folder `from` to `to`, files only.
fn copy_folder(from: &Path, to: &Path) -> Done<()> {
    let mut files = vec![];
    files_ending(from, "", &mut files)?;
    for file in files {
        let relative = file.strip_prefix(from).unwrap_or(&file);
        copy_file(&file, &to.join(relative))?;
    }
    Ok(())
}

/// The IR tree of the library: its `tree ir` folders in the layout of the raptor checkout, and the archives under `target/release`;
/// none when the library states no `tree ir` line.
fn stage_ir(stated: &Stated, root: &Path, ir: &Path) -> Done<Option<PathBuf>> {
    let _ = fs::remove_dir_all(ir);
    let folders: Vec<&String> = stated
        .lines
        .iter()
        .filter_map(|input| match input {
            Input::Tree { name, path } if name == "ir" => Some(path),
            _ => None,
        })
        .collect();
    if folders.is_empty() {
        return Ok(None);
    }
    for path in folders {
        let inside = path.strip_prefix("raptor/").ok_or_else(|| {
            Refusal::bad(format!(
                "the ir tree line {path} of the inputs of {} is not in the raptor checkout",
                stated.backend
            ))
        })?;
        println!("cargo:rerun-if-changed={}", root.join(path).display());
        copy_folder(&root.join(path), &ir.join(inside))?;
    }
    for archive in ARCHIVES {
        let built = root.join("raptor/target/release").join(archive);
        if !built.is_file() {
            return Err(Refusal::bad(format!(
                "{} is missing: build the IR and wings crates of the raptor checkout in release first",
                built.display()
            )));
        }
        println!("cargo:rerun-if-changed={}", built.display());
        copy_file(&built, &ir.join("target/release").join(archive))?;
    }
    Ok(Some(ir.to_path_buf()))
}

/// Stages the files of `files` (a path under `root`, the name it is served under) into `out`, and gives `out`.
///
/// # Errors
/// Refuses a file that does not exist, naming it.
pub fn stage_files(root: &Path, files: &[(&str, &str)], out: &Path) -> Done<PathBuf> {
    let _ = fs::remove_dir_all(out);
    fs::create_dir_all(out).map_err(|e| Refusal::io("cannot make", out, &e))?;
    for (from, served) in files {
        let source = root.join(from);
        if !source.is_file() {
            return Err(Refusal::bad(format!("{} is missing", source.display())));
        }
        println!("cargo:rerun-if-changed={}", source.display());
        copy_file(&source, &out.join(served))?;
    }
    Ok(out.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checkout layout under a folder of its own, with the files `files` (path, text), and the statement of a library over it.
    fn layout(name: &str, files: &[(&str, String)], inputs: &str) -> (PathBuf, Stated) {
        let root =
            std::env::temp_dir().join(format!("toolkit-prune-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (path, text) in files {
            let file = root.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, text).unwrap();
        }
        let lines = crate::inputs::parse(inputs).unwrap();
        let stated = Stated {
            backend: "demo".into(),
            lines,
            words: vec![],
        };
        (root, stated)
    }

    /// Oracle: the files a hand-made checkout holds. The source names `aether/a.h`; `a.h` includes `eagle/e.h` and, by a name
    /// beside it, `b.h`; the raise folder's header is an entry whatever names it; `unused.h` is reached by nothing.
    fn files() -> Vec<(&'static str, String)> {
        vec![
            (
                "aether/rs/w/src/lib.rs",
                format!("const T: &str = \"{I} <aether/a.h>\\n{I} \\\"plugin/p.h\\\"\";"),
            ),
            (
                "aether/aether/a.h",
                format!("{I} <eagle/e.h>\n{I} \"b.h\"\n{I} <vector>\n"),
            ),
            ("aether/aether/b.h", "// b\n".to_string()),
            ("aether/aether/unused.h", "// unused\n".to_string()),
            (
                "aether/aether/raise/r.h",
                format!("#  {} <aether/b.h>\n", &I[1..]),
            ),
            ("eagle/eagle/e.h", "// e\n".to_string()),
            ("eagle/plugin/p.h", "// p\n".to_string()),
            ("raptor/rs/ir/include/ir.h", "// ir\n".to_string()),
            ("raptor/target/release/libraptor_ir.a", "a".to_string()),
            ("raptor/target/release/libraptor_wings.a", "w".to_string()),
        ]
    }

    /// The directive word, spelt so that no source of this crate states an include of its own.
    const I: &str = concat!("#inc", "lude");

    const INPUTS: &str = "crate aether/rs/w\ntree ir raptor/rs/ir/include\n";

    #[test]
    fn the_headers_the_sources_reach_are_copied_and_no_others() {
        let (root, stated) = layout("reach", &files(), INPUTS);
        let out = root.join("out");
        let pruned = prune(&stated, &root, &out).unwrap();
        let held = |tree: &Path, name: &str| tree.join(name).is_file();
        assert!(held(&pruned.aether, "aether/a.h") && held(&pruned.aether, "aether/b.h"));
        assert!(held(&pruned.aether, "aether/raise/r.h"));
        assert!(held(&pruned.eagle, "eagle/e.h") && held(&pruned.eagle, "plugin/p.h"));
        assert!(!held(&pruned.aether, "aether/unused.h"));
        let ir = pruned.ir.unwrap();
        assert!(held(&ir, "rs/ir/include/ir.h") && held(&ir, "target/release/libraptor_ir.a"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_library_that_states_no_ir_tree_stages_none() {
        let (root, stated) = layout("no_ir", &files(), "crate aether/rs/w\n");
        let pruned = prune(&stated, &root, &root.join("out")).unwrap();
        assert!(pruned.ir.is_none());
        assert!(!root.join("out/ir").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_crate_without_a_source_folder_is_refused_by_name() {
        let (root, stated) = layout(
            "crate",
            &files(),
            "crate aether/rs/no_such_crate\ntree ir raptor/rs/ir/include\n",
        );
        let why = prune(&stated, &root, &root.join("out")).unwrap_err();
        assert!(
            why.message.contains("aether/rs/no_such_crate"),
            "{}",
            why.message
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_header_in_neither_checkout_and_a_missing_archive_are_refused_by_name() {
        let mut held = files();
        held.push(("aether/rs/w/src/more.rs", format!("{I} <aether/gone.h>")));
        let (root, stated) = layout("gone", &held, INPUTS);
        let why = prune(&stated, &root, &root.join("out")).unwrap_err();
        assert!(why.message.contains("aether/gone.h"), "{}", why.message);
        fs::remove_dir_all(&root).unwrap();
        let few: Vec<_> = files()
            .into_iter()
            .filter(|(path, _)| !path.ends_with("libraptor_wings.a"))
            .collect();
        let (root, stated) = layout("archive", &few, INPUTS);
        let why = prune(&stated, &root, &root.join("out")).unwrap_err();
        assert!(why.message.contains("libraptor_wings.a"), "{}", why.message);
        fs::remove_dir_all(root).unwrap();
    }
}

//! For an AERIE's build script: turns header folders (a stated `tree` input, or a folder `prune` wrote) into the Rust source of its embedded trees, so the library carries the headers it compiles
//! against and reads nothing from the machine at run time.
use crate::refusal::{Done, Refusal};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

/// The files under `dir`, as paths relative to it, in name order.
fn files_under(dir: &Path, relative: &Path, out: &mut Vec<PathBuf>) -> Done<()> {
    let read = fs::read_dir(dir).map_err(|e| Refusal::io("cannot read", dir, &e))?;
    let mut entries: Vec<PathBuf> = read.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        let name = relative.join(path.file_name().unwrap_or_default());
        if path.is_dir() {
            files_under(&path, &name, out)?;
        } else {
            out.push(name);
        }
    }
    Ok(())
}

/// Writes to `out` the source of `pub static TREES: &[toolkit::HeaderTree]`: one tree for each `(name, folder)` of `trees`, whose
/// files are those under the folder, embedded by `include_bytes!`. Prints the `cargo:rerun-if-changed` line of each folder.
///
/// # Errors
/// Refuses a folder that cannot be read, or an `out` that cannot be written.
pub fn write_table(trees: &[(&str, PathBuf)], out: &Path) -> Done<()> {
    let mut source = String::from(
        "/// The header trees this library embeds.\npub static TREES: &[toolkit::HeaderTree] = &[\n",
    );
    for (name, folder) in trees {
        println!("cargo:rerun-if-changed={}", folder.display());
        let root = fs::canonicalize(folder).map_err(|e| Refusal::io("cannot read", folder, &e))?;
        let mut files = vec![];
        files_under(&root, Path::new(""), &mut files)?;
        let _ = writeln!(
            source,
            "    toolkit::HeaderTree {{ name: {name:?}, files: &["
        );
        for relative in files {
            let _ = writeln!(
                source,
                "        ({:?}, include_bytes!({:?}) as &[u8]),",
                relative.to_string_lossy(),
                root.join(&relative).to_string_lossy()
            );
        }
        source.push_str("    ] },\n");
    }
    source.push_str("];\n");
    fs::write(out, source).map_err(|e| Refusal::io("cannot write", out, &e))
}

/// Writes to `out` the source of `pub static DOCUMENTS: &[(&str, &str)]`: one entry for each `.json` file directly under `folder`
/// (its file name and its text, embedded by `include_str!`), in name order. Prints the `cargo:rerun-if-changed` line of each file.
///
/// # Errors
/// Refuses a folder that cannot be read, or an `out` that cannot be written.
pub fn write_documents(folder: &Path, out: &Path) -> Done<()> {
    let root = fs::canonicalize(folder).map_err(|e| Refusal::io("cannot read", folder, &e))?;
    let mut files: Vec<PathBuf> = fs::read_dir(&root)
        .map_err(|e| Refusal::io("cannot read", &root, &e))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    files.sort();
    let mut source = String::from(
        "/// The data documents this library holds, compiled in: each a file name and its text.\npub static DOCUMENTS: &[(&str, &str)] = &[\n",
    );
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let _ = writeln!(
            source,
            "    ({:?}, include_str!({:?})),",
            file.file_name().unwrap_or_default().to_string_lossy(),
            file.to_string_lossy()
        );
    }
    source.push_str("];\n");
    fs::write(out, source).map_err(|e| Refusal::io("cannot write", out, &e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_becomes_a_tree_with_its_files_in_name_order() {
        let dir = std::env::temp_dir().join(format!("toolkit-embed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("inc/sub")).unwrap();
        fs::write(dir.join("inc/b.h"), "b").unwrap();
        fs::write(dir.join("inc/sub/a.h"), "a").unwrap();
        let out = dir.join("trees.rs");
        write_table(&[("demo", dir.join("inc"))], &out).unwrap();
        let text = fs::read_to_string(out).unwrap();
        let (b, a) = (
            text.find("\"b.h\"").unwrap(),
            text.find("\"sub/a.h\"").unwrap(),
        );
        assert!(
            b < a && text.contains("name: \"demo\"") && text.contains("include_bytes!"),
            "{text}"
        );
    }

    #[test]
    fn the_json_files_of_a_folder_become_documents_in_name_order() {
        let dir = std::env::temp_dir().join(format!("toolkit-documents-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("b.json"), "{}").unwrap();
        fs::write(dir.join("a.json"), "{}").unwrap();
        fs::write(dir.join("notes.txt"), "x").unwrap();
        let out = dir.join("documents.rs");
        write_documents(&dir, &out).unwrap();
        let text = fs::read_to_string(out).unwrap();
        let (a, b) = (
            text.find("\"a.json\"").unwrap(),
            text.find("\"b.json\"").unwrap(),
        );
        assert!(
            a < b && !text.contains("notes.txt") && text.contains("include_str!"),
            "{text}"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}

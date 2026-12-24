//! For a backend's build scripts: the stated inputs of the library (`backends/<id>/inputs.txt`) and the identity computed over
//! exactly them. A library is built from what its list states and from nothing else, so the identity, a digest of every stated
//! file and word, changes whenever anything the library is built from changes, and only then.
//!
//! The list has one input per line, `<kind> <path>`, every path relative to the folder that holds the checkouts side by side
//! (`aerie`, `aether`, `eagle`, `raptor`); blank lines and `#` comment lines are skipped. The kinds:
//! - `crate <path>`: a Rust package, every file of its folder but its `target/` and `tests/`;
//! - `tree <name> <path>`: a header root the library embeds as `<name>`, every file under it less the `except` lines;
//! - `runtime <group>`: a group of the runtime's source list (`eagle/eagle/door/sources.txt`): the list and the group's sources;
//! - `file <path>`: one file;
//! - `built <path> <command>`: an artifact the command makes from sources the list states by their own lines;
//! - `except <path>`: removed from what the `tree` lines expand to.
//!
//! Words are inputs too: the build's profile, target triple and features, and the version text of each tool the build runs.
//! Hidden entries (a name that begins with `.`) and `target` folders are never inputs: they hold a checkout's own records and
//! build outputs, which differ between two checkouts of the same commits.
use crate::door_sources::{self, Group};
use crate::refusal::{Done, Refusal};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The first bytes the identity digests: the name and form of the rule, so an identity of another rule never equals one of this.
const IDENTITY_FORM: &str = "aerie-library-identity/1\0";
/// The runtime's source list, which names the groups of `runtime` lines.
pub const RUNTIME_LIST: &str = "eagle/eagle/door/sources.txt";

/// One stated input, as its line names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A Rust package, by its folder.
    Crate(String),
    /// A header root embedded under `name`.
    Tree {
        /// The name the library embeds the tree as.
        name: String,
        /// The root folder.
        path: String,
    },
    /// A group of the runtime's source list.
    Runtime(String),
    /// One file.
    File(String),
    /// An artifact made by `command` from sources stated by other lines.
    Built {
        /// The artifact.
        path: String,
        /// The command that makes it.
        command: String,
    },
    /// A path removed from what the `tree` lines expand to.
    Except(String),
    /// What the environment decides: with no `finds`, the one variable `names` holds, whose value (empty when unset) is a word of
    /// the identity; with `finds: Some(tool)`, the variables that find the tool `tool`, whose version is the word `tool`.
    Env {
        /// The variable names, in order.
        names: Vec<String>,
        /// The tool the names find, when they find one.
        finds: Option<String>,
    },
}

/// The stated inputs of one library: its lines and the words of the build that reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stated {
    /// The backend id: the name of the folder that holds `inputs.txt`.
    pub backend: String,
    /// The lines of `inputs.txt`, in order.
    pub lines: Vec<Input>,
    /// The words of the build, `(name, value)`: profile, target triple, features and tool versions.
    pub words: Vec<(String, String)>,
}

/// The lines of the list `text`.
///
/// # Errors
/// Refuses a line of an unknown kind, a line of a known kind with the wrong number of words, and a `runtime` line that names a
/// group the runtime does not have, naming the line.
pub fn parse(text: &str) -> Done<Vec<Input>> {
    let mut lines = vec![];
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let refused = || {
            Refusal::bad(format!(
                "inputs.txt: the line {line:?} is not one of `crate <path>`, `tree <name> <path>`, `runtime <group>`, \
                 `file <path>`, `built <path> <command>`, `except <path>`, `env <NAME>`, \
                 `env <NAME>... finds <tool>`"
            ))
        };
        let words: Vec<&str> = line.split_whitespace().collect();
        let input = match words.as_slice() {
            ["crate", path] => Input::Crate((*path).to_string()),
            ["tree", name, path] => Input::Tree {
                name: (*name).to_string(),
                path: (*path).to_string(),
            },
            ["runtime", group] => {
                Group::named(group).ok_or_else(refused)?;
                Input::Runtime((*group).to_string())
            }
            ["file", path] => Input::File((*path).to_string()),
            ["built", path, _, ..] => Input::Built {
                path: (*path).to_string(),
                command: line
                    .splitn(3, char::is_whitespace)
                    .nth(2)
                    .unwrap_or_default()
                    .trim()
                    .trim_matches('"')
                    .to_string(),
            },
            ["except", path] => Input::Except((*path).to_string()),
            ["env", name] if *name != "finds" => Input::Env {
                names: vec![(*name).to_string()],
                finds: None,
            },
            ["env", names @ .., "finds", tool]
                if !names.is_empty() && !names.contains(&"finds") =>
            {
                Input::Env {
                    names: names.iter().map(|name| (*name).to_string()).collect(),
                    finds: Some((*tool).to_string()),
                }
            }
            _ => return Err(refused()),
        };
        lines.push(input);
    }
    Ok(lines)
}

/// The path every line names under `root`, the runtime's list for a `runtime` line.
fn named_path(input: &Input) -> &str {
    match input {
        Input::Crate(path)
        | Input::Tree { path, .. }
        | Input::File(path)
        | Input::Built { path, .. }
        | Input::Except(path) => path,
        Input::Runtime(_) => RUNTIME_LIST,
        Input::Env { .. } => "",
    }
}

/// The stated inputs of the library whose list is `inputs_txt`, with the words of the build that runs this (a build script:
/// the variables cargo sets for one, the compiler `CXX` when the list states a runtime group).
///
/// # Errors
/// Refuses an unreadable list, a line `parse` refuses, a path that does not exist under `root` (by its line), and a word the
/// build cannot state (a variable cargo sets for a build script that is unset, a tool that does not answer its version ask).
pub fn read_stated(inputs_txt: &Path, root: &Path) -> Done<Stated> {
    let text =
        fs::read_to_string(inputs_txt).map_err(|e| Refusal::io("cannot read", inputs_txt, &e))?;
    let lines = parse(&text)?;
    for input in &lines {
        let path = named_path(input);
        if !path.is_empty() && !root.join(path).exists() {
            return Err(Refusal::bad(format!(
                "{}: the stated input {path} does not exist under {}",
                inputs_txt.display(),
                root.display()
            )));
        }
    }
    let backend = inputs_txt
        .parent()
        .and_then(Path::file_name)
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| {
            Refusal::bad(format!(
                "{} is not in a backend's folder",
                inputs_txt.display()
            ))
        })?;
    let runs_compiler = lines.iter().any(|input| matches!(input, Input::Runtime(_)));
    let mut words = build_words(runs_compiler)?;
    words.extend(env_words(&lines, |name| std::env::var(name).ok()));
    Ok(Stated {
        backend,
        lines,
        words,
    })
}

/// The words the `env` lines of `lines` state without a tool: each variable's value (empty when `lookup` finds none), named by
/// the variable.
pub fn env_words(
    lines: &[Input],
    lookup: impl Fn(&str) -> Option<String>,
) -> Vec<(String, String)> {
    lines
        .iter()
        .filter_map(|input| match input {
            Input::Env { names, finds: None } => Some(names),
            _ => None,
        })
        .flatten()
        .map(|name| (name.clone(), lookup(name).unwrap_or_default()))
        .collect()
}

impl Stated {
    /// States the word `tool`: the version the build ran of the tool the list's `env ... finds <tool>` line names the finders of,
    /// or `none` when the machine has no such tool.
    ///
    /// # Errors
    /// Refuses a tool the list has no `finds` line for.
    pub fn finds_tool(&mut self, tool: &str, version: Option<String>) -> Done<()> {
        let stated = self
            .lines
            .iter()
            .any(|input| matches!(input, Input::Env { finds: Some(found), .. } if found == tool));
        if !stated {
            return Err(Refusal::bad(format!(
                "inputs.txt of {} has no line `env <NAME>... finds {tool}`: the version of {tool} is not a stated word",
                self.backend
            )));
        }
        self.words.push((
            tool.to_string(),
            version.unwrap_or_else(|| "none".to_string()),
        ));
        Ok(())
    }
}

/// The value of the variable `name` that cargo sets for a build script.
fn cargo_variable(name: &str) -> Done<String> {
    std::env::var(name).map_err(|_| {
        Refusal::bad(format!(
            "{name} is not set: the stated inputs are read by a build script, for which cargo sets it"
        ))
    })
}

/// The words of this build: profile, target triple, the features cargo enabled, the compiler's version and, when the library
/// compiles C++ sources, the version of `CXX`.
fn build_words(runs_compiler: bool) -> Done<Vec<(String, String)>> {
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(name, _)| name.strip_prefix("CARGO_FEATURE_").map(str::to_lowercase))
        .collect();
    features.sort();
    let mut words = vec![
        ("profile".to_string(), cargo_variable("PROFILE")?),
        ("target".to_string(), cargo_variable("TARGET")?),
        ("features".to_string(), features.join(",")),
        (
            "rustc".to_string(),
            tool_version(&cargo_variable("RUSTC")?, "-vV")?,
        ),
    ];
    if runs_compiler {
        let cxx = std::env::var("CXX").map_err(|_| {
            Refusal::bad("CXX is not set: it names the C++ compiler the library's runtime sources are built with")
        })?;
        words.push(("cxx".to_string(), tool_version(&cxx, "--version")?));
    }
    Ok(words)
}

/// What `program` prints when asked `version_flag`: its version text, a word of the identity.
///
/// # Errors
/// Refuses a program that does not run or does not succeed, naming it.
pub fn tool_version(program: &str, version_flag: &str) -> Done<String> {
    let done = Command::new(program)
        .arg(version_flag)
        .output()
        .map_err(|e| Refusal::bad(format!("{program} {version_flag} did not run: {e}")))?;
    if !done.status.success() {
        return Err(Refusal::bad(format!(
            "{program} {version_flag} failed: {}",
            done.status
        )));
    }
    Ok(String::from_utf8_lossy(&done.stdout).into_owned())
}

/// Whether the folder entry `name` is never an input: hidden, or a build output folder.
fn never_input(name: &str, is_dir: bool) -> bool {
    name.starts_with('.') || (is_dir && name == "target")
}

/// Adds every file under `folder` (whose path relative to the root is `relative`) to `out`, leaving out the folders `skip` names
/// directly under `folder`.
fn walk(
    folder: &Path,
    relative: &str,
    skip: &[&str],
    out: &mut BTreeMap<String, PathBuf>,
) -> Done<()> {
    let read = fs::read_dir(folder).map_err(|e| Refusal::io("cannot read", folder, &e))?;
    for entry in read {
        let entry = entry.map_err(|e| Refusal::io("cannot read", folder, &e))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = path.is_dir();
        if never_input(&name, is_dir) || (is_dir && skip.contains(&name.as_str())) {
            continue;
        }
        let below = format!("{relative}/{name}");
        if is_dir {
            walk(&path, &below, &[], out)?;
        } else {
            out.insert(below, path);
        }
    }
    Ok(())
}

/// Whether `path` is `prefix` or lies under it, by whole path components.
fn under(path: &str, prefix: &str) -> bool {
    path == prefix
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// The folder under `root` of the one `tree <name> <path>` line the statement holds: a header root the build compiles or
/// embeds by its stated name, never by a path of its own.
///
/// # Errors
/// Refuses a name that no `tree` line states, or that two lines state, naming it.
pub fn tree_root(stated: &Stated, root: &Path, name: &str) -> Done<PathBuf> {
    let mut paths = stated.lines.iter().filter_map(|input| match input {
        Input::Tree { name: held, path } if held == name => Some(path),
        _ => None,
    });
    match (paths.next(), paths.next()) {
        (Some(path), None) => Ok(root.join(path)),
        (None, _) => Err(Refusal::bad(format!(
            "inputs.txt of {} states no `tree {name} <path>` line: the build needs that header root",
            stated.backend
        ))),
        (Some(_), Some(_)) => Err(Refusal::bad(format!(
            "inputs.txt of {} states the tree {name} on more than one line: the build takes one root by that name",
            stated.backend
        ))),
    }
}

/// The files the stated lines expand to, by their path relative to `root`, in sorted order and each once.
///
/// # Errors
/// Refuses a folder that cannot be read and a runtime list that does not parse.
pub fn files(stated: &Stated, root: &Path) -> Done<BTreeMap<String, PathBuf>> {
    let excepted: Vec<&str> = stated
        .lines
        .iter()
        .filter_map(|input| match input {
            Input::Except(path) => Some(path.as_str()),
            _ => None,
        })
        .collect();
    let mut found = BTreeMap::new();
    for input in &stated.lines {
        match input {
            Input::Crate(path) => walk(&root.join(path), path, &["tests"], &mut found)?,
            Input::Tree { path, .. } => {
                let mut tree = BTreeMap::new();
                walk(&root.join(path), path, &[], &mut tree)?;
                tree.retain(|relative, _| !excepted.iter().any(|except| under(relative, except)));
                found.extend(tree);
            }
            Input::Runtime(group) => {
                let list_path = root.join(RUNTIME_LIST);
                let text = fs::read_to_string(&list_path)
                    .map_err(|e| Refusal::io("cannot read", &list_path, &e))?;
                let list = door_sources::parse(&text)?;
                let folder = RUNTIME_LIST
                    .rsplit_once('/')
                    .map_or("", |(folder, _)| folder);
                let group = Group::named(group)
                    .ok_or_else(|| Refusal::bad(format!("no runtime group {group}")))?;
                found.insert(RUNTIME_LIST.to_string(), list_path);
                for source in list.sources.iter().filter(|source| source.group == group) {
                    let relative = format!("{folder}/{}", source.path);
                    found.insert(relative.clone(), root.join(relative));
                }
            }
            Input::File(path) => {
                found.insert(path.clone(), root.join(path));
            }
            Input::Built { .. } | Input::Except(_) | Input::Env { .. } => {}
        }
    }
    Ok(found)
}

/// The include roots of the stated header trees a runtime's sources include by their checkout's name: for a tree of the `aether` or
/// `eagle` checkout (the headers are named `aether/...` and `eagle/...`, so the root is the folder above them) that checkout, for
/// the `raptor` tree the folder the line names (the integer header sits directly in it). Each root once, in the order stated.
#[must_use]
pub fn include_roots(stated: &Stated, root: &Path) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = vec![];
    for input in &stated.lines {
        let Input::Tree { name, path } = input else {
            continue;
        };
        let folder = match name.as_str() {
            "aether" | "eagle" => Path::new(path).components().next().map(|c| root.join(c)),
            "raptor" => Some(root.join(path)),
            _ => None,
        };
        if let Some(folder) = folder.filter(|folder| !roots.contains(folder)) {
            roots.push(folder);
        }
    }
    roots
}

/// The identity of the library: sha256, as 64 hex digits, over the form text, the backend id, every word `name=value` in sorted
/// order (a `built` line is the word `built <path>=<command>`: its bytes depend on the folder it was built in, its sources are
/// stated by their own lines), then every file of [`files`] as `path\0bytes\0`. Paths are relative to `root`, so two checkouts
/// of the same commits in two folders have one identity.
///
/// # Errors
/// As [`files`], and a stated file that cannot be read.
pub fn identity(stated: &Stated, root: &Path) -> Done<String> {
    let mut words: Vec<String> = stated
        .words
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .chain(stated.lines.iter().filter_map(|input| match input {
            Input::Built { path, command } => Some(format!("built {path}={command}")),
            _ => None,
        }))
        .collect();
    words.sort();
    let mut data = Vec::from(IDENTITY_FORM.as_bytes());
    data.extend_from_slice(stated.backend.as_bytes());
    data.push(0);
    for word in words {
        data.extend_from_slice(word.as_bytes());
        data.push(0);
    }
    for (relative, path) in files(stated, root)? {
        data.extend_from_slice(relative.as_bytes());
        data.push(0);
        data.extend(fs::read(&path).map_err(|e| Refusal::io("cannot read", &path, &e))?);
        data.push(0);
    }
    Ok(codec::sha256::hex(&data))
}

/// Prints the cargo lines that rerun the build script when an input changes: one `rerun-if-changed` per stated file and one
/// `rerun-if-env-changed` for each variable a word is read from.
///
/// # Errors
/// As [`files`].
pub fn announce(stated: &Stated, root: &Path) -> Done<()> {
    for path in files(stated, root)?.values() {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    if stated.words.iter().any(|(name, _)| name == "cxx") {
        println!("cargo::rerun-if-env-changed=CXX");
    }
    for input in &stated.lines {
        if let Input::Env { names, .. } = input {
            for name in names {
                println!("cargo::rerun-if-env-changed={name}");
            }
        }
    }
    Ok(())
}

/// The abi number the door's header `aerie/contract/aerie.h` under `root` defines (`#define OB_ABI <n>`).
///
/// # Errors
/// Refuses an unreadable header and one that defines no number.
pub fn abi(root: &Path) -> Done<u32> {
    let header = root.join("aerie/contract/aerie.h");
    let text = fs::read_to_string(&header).map_err(|e| Refusal::io("cannot read", &header, &e))?;
    text.lines()
        .find_map(|line| line.strip_prefix("#define OB_ABI "))
        .and_then(|rest| rest.trim().parse().ok())
        .ok_or_else(|| Refusal::bad(format!("{} defines no OB_ABI number", header.display())))
}

/// For a library's build script: announces the stated inputs to cargo and writes into `out` the library's identity
/// (`identity.txt`) and the abi number of the door's header (`abi.rs`, a Rust constant expression).
///
/// # Errors
/// As [`identity`] and [`abi`], and a file of `out` that cannot be written.
pub fn write_build_facts(stated: &Stated, root: &Path, out: &Path) -> Done<()> {
    announce(stated, root)?;
    let write = |name: &str, text: String| {
        let file = out.join(name);
        fs::write(&file, text).map_err(|e| Refusal::io("cannot write", &file, &e))
    };
    write("identity.txt", identity(stated, root)?)?;
    write("abi.rs", abi(root)?.to_string())
}

#[cfg(test)]
#[path = "inputs_tests.rs"]
mod tests;

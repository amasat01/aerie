//! Leg 1 of `ci/isolation.sh`: what the build of one library read, as far as the build left a trace of it, is within the
//! expansion of its `inputs.txt`, and the environment names it read are the ones its identity reads.
//!
//! Usage: `read_set <checkouts root> <backend id> <library name> <messages> <system roots> <stated list out> <metadata>`, and
//! `read_set says <messages> <metadata>` (what cargo said of the build, one line each, for the script).
//!
//! Nothing here knows where cargo places things: `<messages>` is what the build printed with `--message-format=json -vv` and
//! `<metadata>` what `cargo metadata --format-version 1` prints. The expansion is `toolkit::inputs::files` (the files the identity
//! hashes) and the path of each `built` line; it is written, one resolved path per line, to `<stated list out>` for the script's
//! other legs. The traces read, all by `toolkit::depfile`: the dependency file cargo writes beside each file it hands out (the
//! file a `compiler-artifact` names, with `.d`: every source of it and of all it links), and of every build script run (`build-script-executed`) its `rerun-if-changed` paths (the
//! lines cargo prints of the run, `[<package> <version>] cargo::...`, beside its messages when built with `-vv`; a relative path
//! from its package's folder) and every compiler dependency file in its out folder. Cargo prints a run's lines only when the
//! script runs in that build, so the leg reads a build in which every build script ran. Every path is RESOLVED (links followed) before it is tested, and the stated set
//! holds the resolved paths of its plain files only: a read through a link lands where the link points, and a stated link whose
//! target the list does not state is refused by name (the identity hashes such a link's target under the link's name). A path
//! under an out folder or a folder a compile wrote into is the build's own; a path outside the root and under a system root
//! (space separated) is the machine's; every other path must be stated. A folder read is stated when every file under it is.
//!
//! Environment: the names rustc recorded (`# env-dep:` lines of its dependency files in the folders a compile wrote into) and
//! the `rerun-if-env-changed` names of the build scripts. Accepted are the names cargo sets for a build (`OUT_DIR`, `CARGO_*`,
//! `DEP_*`, `TARGET`, `HOST`, `PROFILE`, `OPT_LEVEL`, `DEBUG`, `NUM_JOBS`, `RUSTC*`), which enter the identity as the build's
//! words, `CXX` when the list states a `runtime` group (the identity's `cxx` word), and the names an `env` line of the list
//! states (`env NAME`: the value is a word; `env NAME... finds TOOL`: the names find the tool whose version is the word TOOL);
//! any other name is RED by name.
//!
//! Not seen here: a read that leaves no trace (a build script's plain file read with no `rerun-if-changed` line); the `untraced`
//! leg of the script answers for those whose bytes reach the build. Exit 1 on any RED, and when the read set lacks the
//! backend's own `src/lib.rs`, cargo stated no build script run, or the expansion is empty (the leg examined nothing).
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use toolkit::depfile;
use toolkit::inputs::{files, parse, Input, Stated};

/// How many paths a RED line shows.
const SHOWN: usize = 20;

/// `path` resolved: links followed and `..` taken, as the file system finds it; a path that does not exist, by its text alone.
fn resolved(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| normal(path))
}

/// `path` with its `.` and `..` components resolved by the text alone, as a build names a file through a crate's relative path.
fn normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// The text of `path`, or the reason it cannot be read.
fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|why| format!("cannot read {}: {why}", path.display()))
}

/// The expansion of the backend's list under `root`.
fn expansion(root: &Path, backend: &str) -> Result<BTreeSet<PathBuf>, String> {
    let lines = parse(&read(
        &root.join(format!("aerie/backends/{backend}/inputs.txt")),
    )?)
    .map_err(|why| why.to_string())?;
    let stated = Stated {
        backend: backend.to_string(),
        lines,
        words: vec![],
    };
    let found = files(&stated, root).map_err(|why| why.to_string())?;
    // a `built` artifact is stated by its line (its word enters the identity), not expanded into files
    let built = stated.lines.iter().filter_map(|input| match input {
        Input::Built { path, .. } => Some(root.join(path)),
        _ => None,
    });
    Ok(found
        .values()
        .cloned()
        .chain(built)
        .map(|path| normal(&path))
        .collect())
}

use codec::json::J;

/// What cargo said of one build, its `--message-format=json` lines, each package named by `cargo metadata`.
struct Said {
    /// Each build script run: its package's name and folder, and the out folder cargo gave it.
    runs: Vec<(String, PathBuf, PathBuf)>,
    /// Each file a compile wrote, with its package's name.
    files: Vec<(String, PathBuf)>,
    /// The packages whose build script was compiled anew (so run anew) in this build.
    scripts_compiled: Vec<String>,
    /// The lines cargo printed of each package's build script runs in this build, by package name.
    printed: BTreeMap<String, Vec<String>>,
    /// The folder cargo runs the compiler in: a relative path in a compiler dependency file is taken from it.
    workspace: PathBuf,
}

/// The text of `key` in `json`.
fn text<'a>(json: &'a J, key: &str) -> Option<&'a str> {
    json.get(key).and_then(J::str)
}

/// What cargo said in `messages`, its packages found in `metadata` (`cargo metadata --format-version 1`) by id.
fn said(messages: &str, metadata: &str) -> Result<Said, String> {
    let metadata = codec::json::parse(metadata)?;
    let mut packages: BTreeMap<&str, (String, PathBuf)> = BTreeMap::new();
    // the prefix cargo puts before each line it prints of a build script run, `[<name> <version>] `
    let mut prefixes: BTreeMap<String, String> = BTreeMap::new();
    for package in metadata
        .get("packages")
        .map_or_else(Default::default, J::arr)
    {
        let folder = text(package, "manifest_path").and_then(|path| Path::new(path).parent());
        if let (Some(id), Some(name), Some(folder)) =
            (text(package, "id"), text(package, "name"), folder)
        {
            packages.insert(id, (name.to_string(), resolved(folder)));
            if let Some(version) = text(package, "version") {
                prefixes.insert(format!("[{name} {version}] "), name.to_string());
            }
        }
    }
    let mut said = Said {
        runs: vec![],
        files: vec![],
        scripts_compiled: vec![],
        printed: BTreeMap::new(),
        workspace: PathBuf::from(
            text(&metadata, "workspace_root").ok_or("cargo metadata states no workspace_root")?,
        ),
    };
    for line in messages.lines() {
        if !line.starts_with('{') {
            let run_line = prefixes.iter().find_map(|(prefix, name)| {
                line.strip_prefix(prefix.as_str()).map(|rest| (name, rest))
            });
            if let Some((name, rest)) = run_line {
                said.printed
                    .entry(name.clone())
                    .or_default()
                    .push(rest.to_string());
            }
            continue;
        }
        let message = codec::json::parse(line)?;
        let Some((name, folder)) = text(&message, "package_id").and_then(|id| packages.get(id))
        else {
            continue;
        };
        match text(&message, "reason") {
            Some("build-script-executed") => {
                let out =
                    text(&message, "out_dir").ok_or("a build script run without an out_dir")?;
                said.runs
                    .push((name.clone(), folder.clone(), PathBuf::from(out)));
            }
            Some("compiler-artifact") => {
                let files = message
                    .get("filenames")
                    .map_or_else(Default::default, J::strs);
                said.files.extend(
                    files
                        .into_iter()
                        .map(|file| (name.clone(), PathBuf::from(file))),
                );
                let kinds = message
                    .get("target")
                    .and_then(|target| target.get("kind"))
                    .map_or_else(Default::default, J::strs);
                if kinds.iter().any(|kind| kind == "custom-build")
                    && matches!(message.get("fresh"), Some(J::Bool(false)))
                {
                    said.scripts_compiled.push(name.clone());
                }
            }
            _ => {}
        }
    }
    Ok(said)
}

/// The paths a build read, each with where it was read from; the environment names it read; the build script runs of which cargo
/// printed nothing.
type ReadSet = (Vec<(PathBuf, String)>, BTreeSet<String>, Vec<String>);

/// The read set of the build cargo described in `said`: the prerequisites of the dependency file cargo writes beside each file
/// it hands out, the `# env-dep:` names of every rustc dependency file in a folder a compile wrote into, and of every build script run its `rerun-if-changed` paths (a relative one from its
/// package's folder), its `rerun-if-env-changed` names and the prerequisites of every compiler dependency file in its out folder.
fn read_set(said: &Said) -> Result<ReadSet, String> {
    let (mut found, mut names, mut unrecorded) = (vec![], BTreeSet::new(), vec![]);
    // the first rule of a make dependency file lists what the compile read
    let take = |text: &str, source: &str, found: &mut Vec<(PathBuf, String)>| {
        let first = text.split("\n\n").next().unwrap_or_default();
        found.extend(
            depfile::paths(first)
                .into_iter()
                .map(|path| (said.workspace.join(path), source.to_string())),
        );
    };
    for (name, file) in &said.files {
        // the dependency file cargo writes beside each file it hands out: every source of the file and of all it links
        let cargo_d = file.with_extension("d");
        if cargo_d.is_file() {
            take(&read(&cargo_d)?, name, &mut found);
        }
    }
    let compiled: BTreeSet<&Path> = said
        .files
        .iter()
        .filter_map(|(_, file)| file.parent())
        .collect();
    for folder in compiled {
        for path in std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
        {
            // rustc's own dependency files record the environment each compile read
            if path.extension().is_some_and(|ext| ext == "d") && path.is_file() {
                let text = read(&path)?;
                let recorded = text
                    .lines()
                    .filter_map(|line| line.strip_prefix("# env-dep:"));
                names.extend(
                    recorded.map(|rest| rest.split('=').next().unwrap_or(rest).to_string()),
                );
            }
        }
    }
    for (name, folder, out) in &said.runs {
        // a script that ran prints its `rerun-if` lines (without one cargo reruns it on any change of its package); none printed
        // means it did not run in this build, and what it read is not known
        let Some(printed) = said.printed.get(name) else {
            unrecorded.push(format!("{name} ({})", out.display()));
            continue;
        };
        for line in printed {
            let line = line
                .strip_prefix("cargo::")
                .or_else(|| line.strip_prefix("cargo:"))
                .unwrap_or_default();
            if let Some(path) = line.strip_prefix("rerun-if-changed=") {
                found.push((folder.join(path), name.clone()));
            } else if let Some(variable) = line.strip_prefix("rerun-if-env-changed=") {
                names.insert(variable.to_string());
            }
        }
        let mut folders = vec![out.clone()];
        while let Some(next) = folders.pop() {
            for path in std::fs::read_dir(&next)
                .into_iter()
                .flatten()
                .flatten()
                .map(|entry| entry.path())
            {
                if path.is_dir() {
                    folders.push(path);
                } else if path.extension().is_some_and(|ext| ext == "d") {
                    let compile = format!(
                        "{name}: {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                    take(&read(&path)?, &compile, &mut found);
                }
            }
        }
    }
    Ok((found, names, unrecorded))
}

/// Whether the folder `folder` holds files and every one of them is stated.
fn folder_stated(folder: &Path, stated: &BTreeSet<PathBuf>) -> bool {
    let mut held = 0;
    let mut folders = vec![folder.to_path_buf()];
    while let Some(next) = folders.pop() {
        for entry in std::fs::read_dir(&next).into_iter().flatten().flatten() {
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if path.is_dir() {
                folders.push(path);
            } else if stated.contains(&resolved(&path)) {
                held += 1;
            } else {
                return false;
            }
        }
    }
    held > 0
}

/// Whether `name` is one cargo sets for a build: a word of the build the identity reads (profile, target, features, rustc).
fn build_word(name: &str) -> bool {
    ["CARGO_", "DEP_", "RUSTC"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        || [
            "OUT_DIR",
            "TARGET",
            "HOST",
            "PROFILE",
            "OPT_LEVEL",
            "DEBUG",
            "NUM_JOBS",
        ]
        .contains(&name)
}

/// The variables the list's `env` lines state: a value that is a word, or the names that find a tool whose version is one.
fn stated_env_names(list: &str) -> BTreeSet<String> {
    list.lines()
        .filter_map(|line| line.trim().strip_prefix("env "))
        .flat_map(|rest| {
            let words: Vec<&str> = rest.split_whitespace().collect();
            let names = match words.iter().position(|word| *word == "finds") {
                Some(at) => &words[..at],
                None => &words[..],
            };
            names
                .iter()
                .map(|name| (*name).to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The resolved paths of `found`, each once, and those of them, relative to `root`, that are not stated: neither a stated file nor
/// a folder whose files are all stated, not under a folder the build wrote (`own`), and not outside the root under a system root.
fn unstated_reads(
    found: &[(PathBuf, String)],
    stated: &BTreeSet<PathBuf>,
    own: &[PathBuf],
    root: &Path,
    system: &[PathBuf],
) -> (BTreeSet<PathBuf>, Vec<PathBuf>) {
    let mut seen = BTreeSet::new();
    let mut unstated = vec![];
    for (path, _) in found {
        let path = resolved(path);
        if !seen.insert(path.clone())
            || stated.contains(&path)
            || own.iter().any(|folder| path.starts_with(folder))
        {
            continue;
        }
        if path.is_dir() && folder_stated(&path, stated) {
            continue;
        }
        if !path.starts_with(root) && system.iter().any(|r| path.starts_with(r)) {
            continue;
        }
        unstated.push(pathdiff(&path, root));
    }
    (seen, unstated)
}

/// The resolved plain files of `expanded`, how many links it holds, and each link whose target is not one of those files.
fn stated_files(
    expanded: &BTreeSet<PathBuf>,
    root: &Path,
) -> (BTreeSet<PathBuf>, usize, Vec<String>) {
    // a stated link stands for its target, which must itself be stated as a plain file
    let (links, plain): (Vec<&PathBuf>, Vec<&PathBuf>) =
        expanded.iter().partition(|path| path.is_symlink());
    let stated: BTreeSet<PathBuf> = plain.into_iter().map(|path| resolved(path)).collect();
    let stray_links: Vec<String> = links
        .iter()
        .filter(|link| !stated.contains(&resolved(link)))
        .map(|link| {
            format!(
                "{} -> {}",
                pathdiff(link, root).display(),
                resolved(link).display()
            )
        })
        .collect();
    (stated, links.len(), stray_links)
}

/// Runs the leg; the report lines, and whether it is green.
fn leg(arguments: &[String]) -> Result<(String, bool), String> {
    let [root, backend, library, messages, roots, stated_out, metadata] = arguments else {
        return Err("usage: read_set <root> <backend id> <library name> <messages> <system roots> <stated list out> <metadata>".into());
    };
    let root = resolved(Path::new(root));
    let expanded = expansion(&root, backend)?;
    let (stated, links, stray_links) = stated_files(&expanded, &root);
    let listed = stated.iter().fold(String::new(), |mut text, path| {
        let _ = writeln!(text, "{}", path.display());
        text
    });
    std::fs::write(stated_out, listed)
        .map_err(|why| format!("cannot write {stated_out}: {why}"))?;
    let list = read(&root.join(format!("aerie/backends/{backend}/inputs.txt")))?;
    let stated_names = stated_env_names(&list);
    let runs_compiler = list.lines().any(|line| line.starts_with("runtime "));
    let system: Vec<PathBuf> = roots
        .split_whitespace()
        .map(|r| normal(Path::new(r)))
        .collect();
    let said = said(&read(Path::new(messages))?, &read(Path::new(metadata))?)?;
    let (found, read_names, unrecorded) = read_set(&said)?;
    // what the build wrote: every out folder cargo gave a build script, every folder a compile wrote into
    let own: Vec<PathBuf> = said
        .runs
        .iter()
        .map(|(_, _, out)| resolved(out))
        .chain(
            said.files
                .iter()
                .filter_map(|(_, file)| file.parent().map(resolved)),
        )
        .collect();
    let outputs = said.runs.len();
    let (seen, unstated) = unstated_reads(&found, &stated, &own, &root, &system);
    let names: BTreeSet<String> = read_names
        .into_iter()
        .filter(|name| {
            !build_word(name) && (!runs_compiler || name != "CXX") && !stated_names.contains(name)
        })
        .collect();
    let own = root.join(format!("aerie/backends/{backend}/src/lib.rs"));
    let shown = |paths: &[PathBuf]| -> String {
        let first: Vec<String> = paths
            .iter()
            .take(SHOWN)
            .map(|p| p.display().to_string())
            .collect();
        first.join(", ")
    };
    let red = [
        (!seen.contains(&own)).then(|| {
            format!(
                "the read set lacks {}: the build described is not the library's",
                own.display()
            )
        }),
        (outputs == 0 || stated.is_empty()).then(|| {
            format!(
                "{outputs} build script runs, {} stated files: the leg examined nothing",
                stated.len()
            )
        }),
        (!unrecorded.is_empty()).then(|| {
            format!(
                "build script runs of which cargo printed no line (not run in the build read): {}",
                unrecorded.join(", ")
            )
        }),
        (!unstated.is_empty()).then(|| {
            format!(
                "{} paths read by the build of {library} are not stated inputs: {}",
                unstated.len(),
                shown(&unstated)
            )
        }),
        (!stray_links.is_empty()).then(|| {
            format!(
                "stated links whose target the list does not state: {}",
                stray_links.join(", ")
            )
        }),
        (!names.is_empty()).then(|| {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            format!(
                "the build of {library} reads environment names its identity does not: {}",
                names.join(", ")
            )
        }),
    ];
    let mut report = format!(
        "read set of {library}: {} paths from its compiler dependency files and {outputs} build script runs; stated: {} files, {} links\n",
        seen.len(),
        stated.len(),
        links
    );
    for line in red.iter().flatten() {
        let _ = writeln!(report, "RED: {line}");
    }
    Ok((report, red.iter().all(Option::is_none)))
}

/// `path` relative to `root` when it lies under it, else `..` before the whole path.
fn pathdiff(path: &Path, root: &Path) -> PathBuf {
    path.strip_prefix(root)
        .map_or_else(|_| Path::new("..").join(path), Path::to_path_buf)
}

/// `says <messages> <metadata>`: what cargo said of a build, one line each, for the script: `out <package> <out folder>` per
/// build script run, `file <package> <path>` per file a compile wrote, `compiled <package>` per build script compiled anew.
fn says(arguments: &[String]) -> Result<(String, bool), String> {
    let [messages, metadata] = arguments else {
        return Err("usage: read_set says <messages> <metadata>".into());
    };
    let said = said(&read(Path::new(messages))?, &read(Path::new(metadata))?)?;
    let mut lines = String::new();
    for (name, _, out) in &said.runs {
        let _ = writeln!(lines, "out {name} {}", out.display());
    }
    for (name, file) in &said.files {
        let _ = writeln!(lines, "file {name} {}", file.display());
    }
    for name in &said.scripts_compiled {
        let _ = writeln!(lines, "compiled {name}");
    }
    Ok((lines, true))
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let answer = match arguments.split_first() {
        Some((mode, rest)) if mode == "says" => says(rest),
        _ => leg(&arguments),
    };
    match answer {
        Ok((report, green)) => {
            print!("{report}");
            if green {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(why) => {
            println!("RED: {why}");
            ExitCode::FAILURE
        }
    }
}

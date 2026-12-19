//! Leg 1 of `ci/isolation.sh`: what the build of one library read, as far as the build left a trace of it, is within the
//! expansion of its `inputs.txt`, and the environment names it read are the ones its identity reads.
//!
//! Usage: `read_set <checkouts root> <backend id> <library name> <target folder> <system roots> <stated list out> <metadata>`
//!
//! The expansion is `toolkit::inputs::files` (the files the identity hashes) and the path of each `built` line; it is written, one
//! resolved path per line, to `<stated list out>` for the script's other legs. The traces read: the prerequisites of the library's
//! dependency file `<target>/release/lib<name>.d`, every `rerun-if-changed` path of every build script `output`, and the
//! prerequisites of every compiler dependency file (`*.d`) in the scripts' out folders, all by `toolkit::depfile`. Every path is
//! RESOLVED (links followed) before it is tested, and the stated set holds the resolved paths of its plain files only: a read
//! through a link lands where the link points, and a stated link whose target the list does not state is refused by name (the
//! identity hashes such a link's target under the link's name). A path under the target folder is the build's own; a path outside
//! the root and under a system root (space separated) is the machine's; every other path must be stated. A relative
//! `rerun-if-changed` path is taken from its package's folder, found by the run folder's name in `<metadata>` (`cargo metadata
//! --format-version 1`): raptor's core crate prints one. A folder read is stated when every file under it is.
//!
//! Environment: the names rustc recorded (`# env-dep:` lines of the crates' dependency files under `<target>/release/deps`) and
//! the `rerun-if-env-changed` names of the build scripts. Accepted are the names cargo sets for a build (`OUT_DIR`, `CARGO_*`,
//! `DEP_*`, `TARGET`, `HOST`, `PROFILE`, `OPT_LEVEL`, `DEBUG`, `NUM_JOBS`, `RUSTC*`), which enter the identity as the build's
//! words, `CXX` when the list states a `runtime` group (the identity's `cxx` word), and the names an `env` line of the list
//! states (`env NAME`: the value is a word; `env NAME... finds TOOL`: the names find the tool whose version is the word TOOL);
//! any other name is RED by name.
//!
//! Not seen here: a read that leaves no trace (a build script's plain file read with no `rerun-if-changed` line); the `untraced`
//! leg of the script answers for those whose bytes reach the build. Exit 1 on any RED, and when the dependency file lacks the
//! backend's own `src/lib.rs`, no build script output was found, or the expansion is empty (the leg examined nothing).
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

/// The paths a build read, each with where it was read from; the relative `rerun-if-changed` lines no package placed; and the
/// number of build script outputs read.
type ReadSet = (Vec<(PathBuf, String)>, Vec<String>, usize);

/// The read set of the build under `target`: (path, where it was read from), and the relative `rerun-if-changed` lines.
fn read_set(
    target: &Path,
    library: &str,
    packages: &BTreeMap<String, BTreeSet<PathBuf>>,
) -> Result<ReadSet, String> {
    let lib_d = target.join(format!("release/lib{library}.d"));
    let mut found: Vec<(PathBuf, String)> = depfile::paths(&read(&lib_d)?)
        .into_iter()
        .map(|path| (PathBuf::from(path), "rustc".to_string()))
        .collect();
    let mut relative = vec![];
    let mut outputs = 0;
    let runs = target.join("release/build");
    let entries =
        std::fs::read_dir(&runs).map_err(|why| format!("cannot read {}: {why}", runs.display()))?;
    for run in entries.flatten().map(|entry| entry.path()) {
        let output = run.join("output");
        if !output.is_file() {
            continue;
        }
        outputs += 1;
        let script = run
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        for line in read(&output)?.lines() {
            let Some(path) = line
                .strip_prefix("cargo::rerun-if-changed=")
                .or_else(|| line.strip_prefix("cargo:rerun-if-changed="))
            else {
                continue;
            };
            if Path::new(path).is_absolute() {
                found.push((PathBuf::from(path), script.clone()));
                continue;
            }
            let package = script
                .rsplit_once('-')
                .map_or(script.as_str(), |(name, _)| name);
            match packages
                .get(package)
                .map(|folders| folders.iter().collect::<Vec<_>>())
                .as_deref()
            {
                Some([folder]) => found.push((folder.join(path), script.clone())),
                _ => relative.push(format!("{path} ({script}: no one package folder)")),
            }
        }
        let mut folders = vec![run.join("out")];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    folders.push(path);
                } else if path.extension().is_some_and(|ext| ext == "d") {
                    let compile = format!(
                        "{script}: {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                    found.extend(
                        depfile::paths(&read(&path)?)
                            .into_iter()
                            .map(|p| (PathBuf::from(p), compile.clone())),
                    );
                }
            }
        }
    }
    Ok((found, relative, outputs))
}

/// The folders of the packages of `metadata` (the text `cargo metadata --format-version 1` prints), by package name.
fn package_folders(metadata: &str) -> Result<BTreeMap<String, BTreeSet<PathBuf>>, String> {
    let parsed = codec::json::parse(metadata)?;
    let mut folders: BTreeMap<String, BTreeSet<PathBuf>> = BTreeMap::new();
    for package in parsed
        .get("packages")
        .map(codec::json::J::arr)
        .unwrap_or_default()
    {
        let name = package.get("name").and_then(codec::json::J::str);
        let manifest = package.get("manifest_path").and_then(codec::json::J::str);
        if let (Some(name), Some(folder)) = (name, manifest.and_then(|m| Path::new(m).parent())) {
            folders
                .entry(name.to_string())
                .or_default()
                .insert(normal(folder));
        }
    }
    Ok(folders)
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

/// The environment names the build under `target` read: rustc's `# env-dep:` records of every crate it compiled, and every
/// `rerun-if-env-changed` of every build script.
fn environment(target: &Path) -> Result<BTreeSet<String>, String> {
    let mut names = BTreeSet::new();
    let mut take = |text: &str, prefixes: &[&str]| {
        for line in text.lines() {
            if let Some(rest) = prefixes.iter().find_map(|prefix| line.strip_prefix(prefix)) {
                names.insert(rest.split('=').next().unwrap_or(rest).to_string());
            }
        }
    };
    for (folder, file, prefixes) in [
        ("release/deps", None, &["# env-dep:"][..]),
        (
            "release/build",
            Some("output"),
            &[
                "cargo::rerun-if-env-changed=",
                "cargo:rerun-if-env-changed=",
            ][..],
        ),
    ] {
        let entries = std::fs::read_dir(target.join(folder))
            .map_err(|why| format!("cannot read {folder}: {why}"))?;
        for path in entries.flatten().map(|entry| entry.path()) {
            let path = match file {
                Some(name) => path.join(name),
                None if path.extension().is_some_and(|ext| ext == "d") => path,
                None => continue,
            };
            if path.is_file() {
                take(&read(&path)?, prefixes);
            }
        }
    }
    Ok(names)
}

/// The resolved paths of `found`, each once, and those of them, relative to `root`, that are not stated: neither a stated file nor
/// a folder whose files are all stated, not under the target folder, and not outside the root under a system root.
fn unstated_reads(
    found: &[(PathBuf, String)],
    stated: &BTreeSet<PathBuf>,
    target: &Path,
    root: &Path,
    system: &[PathBuf],
) -> (BTreeSet<PathBuf>, Vec<PathBuf>) {
    let mut seen = BTreeSet::new();
    let mut unstated = vec![];
    for (path, _) in found {
        let path = resolved(path);
        if !seen.insert(path.clone()) || stated.contains(&path) || path.starts_with(target) {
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

/// Runs the leg; the report lines, and whether it is green.
fn leg(arguments: &[String]) -> Result<(String, bool), String> {
    let [root, backend, library, target, roots, stated_out, metadata] = arguments else {
        return Err("usage: read_set <root> <backend id> <library name> <target> <system roots> <stated list out> <metadata>".into());
    };
    let (root, target) = (resolved(Path::new(root)), resolved(Path::new(target)));
    let expanded = expansion(&root, backend)?;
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
                pathdiff(link, &root).display(),
                resolved(link).display()
            )
        })
        .collect();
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
    let packages = package_folders(&read(Path::new(metadata))?)?;
    let (found, relative, outputs) = read_set(&target, library, &packages)?;
    let (seen, unstated) = unstated_reads(&found, &stated, &target, &root, &system);
    let names: BTreeSet<String> = environment(&target)?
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
                "the read set lacks {}: the dependency file is not the library's",
                own.display()
            )
        }),
        (outputs == 0 || stated.is_empty()).then(|| {
            format!(
                "{outputs} build script outputs, {} stated files: the leg examined nothing",
                stated.len()
            )
        }),
        (!relative.is_empty())
            .then(|| format!("relative rerun-if-changed paths: {}", relative.join(", "))),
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
        "read set of {library}: {} paths from lib{library}.d, {outputs} build script outputs and their compiler files; stated: {} files, {} links\n",
        seen.len(),
        stated.len(),
        links.len()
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

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match leg(&arguments) {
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

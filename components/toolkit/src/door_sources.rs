//! For a backend's build scripts: the runtime's source list (eagle's `eagle/door/sources.txt`) read into its groups and their
//! flags, and the compiles of its sources. One reader serves every build that compiles the runtime, so the list is the one
//! statement of which file belongs to which group.
use crate::refusal::{Done, Kind, Refusal};
use std::path::{Path, PathBuf};

/// The group of the door a source belongs to, as the list names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// The context, units, plans and planes: every library that runs units.
    Core,
    /// The host engine the core and the device group both drive.
    Host,
    /// The device group: needs the device toolkit's headers and links its runtime.
    Device,
    /// The answers of a library without a device group.
    Absent,
}

impl Group {
    /// The group the list's word `name` stands for.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "core" => Some(Self::Core),
            "host" => Some(Self::Host),
            "device" => Some(Self::Device),
            "absent" => Some(Self::Absent),
            _ => None,
        }
    }
}

/// One source of the door, by its path under `eagle/door/`.
#[derive(Debug, PartialEq, Eq)]
pub struct Source {
    /// The path, relative to `eagle/door/`.
    pub path: String,
    /// The group the list puts it in.
    pub group: Group,
}

/// The door's source list: its sources in list order and the compile flags of each group.
#[derive(Debug, PartialEq, Eq)]
pub struct List {
    /// Every source of every group.
    pub sources: Vec<Source>,
    /// The `flags <group>` lines: the compile flags every C++ file of the group gets.
    pub flags: Vec<(Group, Vec<String>)>,
}

impl List {
    /// The flags of `group`, or `None` when the list has no flags line for it.
    #[must_use]
    pub fn flags_of(&self, group: Group) -> Option<&[String]> {
        self.flags
            .iter()
            .find(|(named, _)| *named == group)
            .map(|(_, flags)| flags.as_slice())
    }
}

/// The list `text` (the door's `sources.txt`): lines `<group> <path>` and `flags <group> <flags...>`. Blank lines and `#` comment
/// lines are skipped.
///
/// # Errors
/// Refuses a line of another shape, or one that names a group the list does not know, naming the line.
pub fn parse(text: &str) -> Done<List> {
    let mut list = List {
        sources: Vec::new(),
        flags: Vec::new(),
    };
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        let refused = || {
            Refusal::bad(format!("sources.txt: the line {line:?} is not `<group> <path>` or `flags <group> <flags>` (groups: core, host, device, absent)"))
        };
        match words.as_slice() {
            ["flags", group, flags @ ..] if !flags.is_empty() => {
                let group = Group::named(group).ok_or_else(refused)?;
                list.flags
                    .push((group, flags.iter().map(ToString::to_string).collect()));
            }
            [group, path] => list.sources.push(Source {
                path: (*path).to_string(),
                group: Group::named(group).ok_or_else(refused)?,
            }),
            _ => return Err(refused()),
        }
    }
    Ok(list)
}

/// One compile of a runtime source: the compiler, its arguments, the source and the object it makes.
#[derive(Debug, Clone)]
pub struct Compile {
    /// The compiler.
    pub program: String,
    /// Its arguments before the dependency, source and output arguments.
    pub args: Vec<String>,
    /// The source file.
    pub source: PathBuf,
    /// The object file it makes; the dependency file sits beside it.
    pub object: PathBuf,
}

/// The sources of `list` in the groups `groups`, in list order: each with its group.
#[must_use]
pub fn sources_of<'a>(list: &'a List, groups: &[Group]) -> Vec<&'a Source> {
    list.sources
        .iter()
        .filter(|source| groups.contains(&source.group))
        .collect()
}

/// Runs one compile with a dependency file and returns the files the compiler read.
fn run(compile: &Compile) -> Done<Vec<String>> {
    let depfile = compile.object.with_extension("d");
    let done = std::process::Command::new(&compile.program)
        .args(&compile.args)
        .args(["-MMD", "-MF"])
        .arg(&depfile)
        .arg("-c")
        .arg(&compile.source)
        .arg("-o")
        .arg(&compile.object)
        .output()
        .map_err(|e| {
            Refusal::new(
                Kind::ToolAbsent,
                format!("{} did not run: {e}", compile.program),
            )
        })?;
    if !done.status.success() {
        return Err(Refusal::new(
            Kind::ToolFailed,
            format!(
                "{} did not compile with {}:\n{}",
                compile.source.display(),
                compile.program,
                String::from_utf8_lossy(&done.stderr)
            ),
        ));
    }
    let text =
        std::fs::read_to_string(&depfile).map_err(|e| Refusal::io("cannot read", &depfile, &e))?;
    Ok(crate::depfile::paths(&text))
}

/// Runs `compiles`, `parallel` at a time, and prints for a build script one `cargo::rerun-if-changed` line for every file each
/// compile read, wherever its include roots found it.
///
/// # Errors
/// The first compile that does not run or fails, with the compiler's own output.
pub fn compile_all(compiles: &[Compile], parallel: usize) -> Done<()> {
    for batch in compiles.chunks(parallel.max(1)) {
        let read: Vec<Done<Vec<String>>> = std::thread::scope(|scope| {
            let running: Vec<_> = batch
                .iter()
                .map(|compile| scope.spawn(move || run(compile)))
                .collect();
            running
                .into_iter()
                .map(|job| {
                    job.join()
                        .unwrap_or_else(|_| Err(Refusal::bad("a compile thread panicked")))
                })
                .collect()
        });
        for files in read {
            for file in files? {
                println!("cargo::rerun-if-changed={file}");
            }
        }
    }
    Ok(())
}

/// The object a source of the door compiles to under `out`: its path with `/` as `_`, extension `o`.
#[must_use]
pub fn object_of(out: &Path, source: &Source) -> PathBuf {
    out.join(source.path.replace('/', "_")).with_extension("o")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: the list written by hand in the layout of the door's own `sources.txt`: comments, one line per source, flags lines.
    const LIST: &str = "# comment\n\ncore Context.cpp\nhost host/Runner.cpp\n# the device group\ndevice device/Fft.cpp\ndevice device/Loop.cu\nabsent device/Absent.cpp\nflags core -O2 -Werror\nflags device -O2\n";

    #[test]
    fn each_line_names_its_group_and_keeps_list_order() {
        let found: Vec<(String, Group)> = parse(LIST)
            .unwrap()
            .sources
            .into_iter()
            .map(|s| (s.path, s.group))
            .collect();
        let want = [
            ("Context.cpp", Group::Core),
            ("host/Runner.cpp", Group::Host),
            ("device/Fft.cpp", Group::Device),
            ("device/Loop.cu", Group::Device),
            ("device/Absent.cpp", Group::Absent),
        ];
        let want: Vec<(String, Group)> = want.iter().map(|(p, g)| ((*p).to_string(), *g)).collect();
        assert_eq!(found, want);
    }

    #[test]
    fn the_sources_of_stated_groups_keep_list_order() {
        let list = parse(LIST).unwrap();
        let found: Vec<&str> = sources_of(&list, &[Group::Absent, Group::Core])
            .iter()
            .map(|s| s.path.as_str())
            .collect();
        assert_eq!(found, ["Context.cpp", "device/Absent.cpp"]);
    }

    #[test]
    fn a_flags_line_gives_its_group_the_flags_in_order() {
        let list = parse(LIST).unwrap();
        assert_eq!(list.flags_of(Group::Core).unwrap(), ["-O2", "-Werror"]);
        assert_eq!(list.flags_of(Group::Device).unwrap(), ["-O2"]);
        assert_eq!(list.flags_of(Group::Host), None);
    }

    #[test]
    fn a_line_of_another_shape_is_refused_by_name() {
        for bad in [
            "opencl a.cpp",
            "a.cpp",
            "core a.cpp b.cpp",
            "flags core",
            "flags opencl -O2",
            "vendor device/Fft.cpp",
        ] {
            let why = parse(bad).unwrap_err().message;
            assert!(why.contains(bad), "{why}");
        }
    }
}

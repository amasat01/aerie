//! What the door's source list and the served architectures turn into for the device build: which sources are built, in which
//! group, with which flags, and the code-generation flags of the CUDA compiler. Read by the build script; its tests run in the
//! crate's test target.

/// The group of the door a source belongs to, as the list names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// The context, units, plans and planes: every library that runs units.
    Core,
    /// The host engine the core and the device group both drive.
    Host,
    /// The device group: needs the CUDA runtime headers and links its runtime.
    Device,
    /// The answers of a library without a device group.
    Absent,
}

impl Group {
    /// The group the list's word `name` stands for.
    fn named(name: &str) -> Option<Self> {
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
pub fn parse(text: &str) -> Result<List, String> {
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
            format!("sources.txt: the line {line:?} is not `<group> <path>` or `flags <group> <flags>` (groups: core, host, device, absent)")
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

/// The `-gencode` flags for the architectures `archs` (compute capabilities as numbers, oldest first): device code for each, and
/// the intermediate code of the newest so a later GPU can still load the library.
pub fn gencode(archs: &[u32]) -> Vec<String> {
    let each = archs.iter().flat_map(|arch| {
        [
            "-gencode".to_string(),
            format!("arch=compute_{arch},code=sm_{arch}"),
        ]
    });
    let newest = archs.last().into_iter().flat_map(|arch| {
        [
            "-gencode".to_string(),
            format!("arch=compute_{arch},code=compute_{arch}"),
        ]
    });
    each.chain(newest).collect()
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
            "cuda device/Fft.cpp",
        ] {
            let why = parse(bad).unwrap_err();
            assert!(why.contains(bad), "{why}");
        }
    }

    /// Oracle: the flags the door owner's own device build line spells for the archs 61 and 90.
    #[test]
    fn gencode_builds_each_arch_and_the_intermediate_code_of_the_newest() {
        assert_eq!(
            gencode(&[61, 90]).join(" "),
            "-gencode arch=compute_61,code=sm_61 -gencode arch=compute_90,code=sm_90 \
             -gencode arch=compute_90,code=compute_90"
        );
        assert_eq!(gencode(&[]), [] as [std::string::String; 0]);
    }
}

//! The C function names an entry must not take: the functions the system headers and the unit's own headers declare with C linkage
//! (an entry is `extern "C"` and would redeclare them). Read from the preprocessed text of those headers by the compiler the
//! table names; the headers, flags and the include block of the unit are the table's and the ask's.
use crate::discover::{Machine, Tool};
use crate::refusal::{Done, Kind, Refusal};
use crate::toolkit::Toolkit;
use crate::witness::{Includes, ProbePlaces};
use crate::{compile, run, wire};
use codec::json::J;
use codec::sha256;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The words that start a declaration of something that is not a function.
const NOT_FUNCTIONS: [&str; 5] = ["typedef", "struct", "union", "enum", "class"];
/// The attribute and assembler-label words whose parenthesised argument is not part of the declaration.
const NOISE: [&str; 6] = [
    "__attribute__",
    "__asm__",
    "__asm",
    "asm",
    "__extension__",
    "__THROW",
];

/// The answers of this process, by key.
static MEMO: Mutex<Option<HashMap<String, Vec<String>>>> = Mutex::new(None);

/// Whether `c` can be part of an identifier.
fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The byte offsets of the whole-word occurrences of `word` in `text`.
fn word_positions(text: &str, word: &str) -> Vec<usize> {
    text.match_indices(word)
        .map(|(at, _)| at)
        .filter(|at| {
            let before = text[..*at].chars().next_back();
            let after = text[at + word.len()..].chars().next();
            !before.is_some_and(word_char) && !after.is_some_and(word_char)
        })
        .collect()
}

/// `stmt` with `(name)` before an opening parenthesis written as `name`: how a header protects a function from a macro.
fn unwrap_parenthesised_names(stmt: &str) -> String {
    let mut out = String::new();
    let mut rest = stmt;
    while let Some(open) = rest.find('(') {
        out.push_str(&rest[..open]);
        let inner = rest[open + 1..].trim_start();
        let end = inner.find(|c: char| !word_char(c)).unwrap_or(inner.len());
        let (name, after) = inner.split_at(end);
        let closed = after.trim_start().strip_prefix(')');
        let wrapped = closed.filter(|tail| {
            !name.is_empty()
                && !name.starts_with(|c: char| c.is_ascii_digit())
                && tail.trim_start().starts_with('(')
        });
        if let Some(tail) = wrapped {
            out.push_str(name);
            rest = tail;
        } else {
            out.push('(');
            rest = &rest[open + 1..];
        }
    }
    out.push_str(rest);
    out
}

/// `stmt` without its first attribute or assembler-label group, or `None` when it has none.
fn without_first_noise(stmt: &str) -> Option<String> {
    let (at, word) = NOISE
        .iter()
        .flat_map(|w| word_positions(stmt, w).into_iter().map(move |at| (at, *w)))
        .min_by_key(|(at, _)| *at)?;
    let after = at + word.len();
    let Some(open) = stmt[after..].find('(').map(|j| after + j) else {
        return Some(format!("{}{}", &stmt[..at], &stmt[after..]));
    };
    let mut depth = 0_i32;
    let mut end = stmt.len();
    for (i, c) in stmt[open..].char_indices() {
        depth += i32::from(c == '(') - i32::from(c == ')');
        if depth == 0 {
            end = open + i + 1;
            break;
        }
    }
    Some(format!("{}{}", &stmt[..at], &stmt[end..]))
}

/// The first identifier of `stmt` that a `(` follows (white space allowed between): the name a declaration declares.
fn first_called(stmt: &str) -> Option<String> {
    let starts = stmt
        .char_indices()
        .filter(|(_, c)| c.is_ascii_alphabetic() || *c == '_');
    for (i, _) in starts {
        let rest = &stmt[i..];
        let end = rest.find(|c: char| !word_char(c)).unwrap_or(rest.len());
        if rest[end..].trim_start().starts_with('(') {
            return Some(rest[..end].to_string());
        }
    }
    None
}

/// The function a one-statement declaration declares, if it declares one.
fn declared_name(stmt: &str) -> Option<String> {
    if stmt.contains('{')
        || NOT_FUNCTIONS
            .iter()
            .any(|w| !word_positions(stmt, w).is_empty())
    {
        return None;
    }
    let mut stmt = unwrap_parenthesised_names(stmt);
    while let Some(shorter) = without_first_noise(&stmt) {
        stmt = shorter;
    }
    first_called(&stmt)
}

/// The text of the blocks that follow `extern "C" {`, up to their closing brace.
fn c_blocks(text: &str) -> Vec<&str> {
    let mut blocks = vec![];
    for (at, _) in text.match_indices("extern") {
        let rest = &text[at + "extern".len()..];
        let spaced = rest.trim_start();
        if spaced.len() == rest.len() {
            continue;
        }
        let Some(after_c) = spaced.strip_prefix("\"C\"") else {
            continue;
        };
        let Some(body) = after_c.trim_start().strip_prefix('{') else {
            continue;
        };
        let mut depth = 1_i32;
        let end = body
            .char_indices()
            .find(|(_, c)| {
                depth += i32::from(*c == '{') - i32::from(*c == '}');
                depth == 0
            })
            .map_or(body.len(), |(i, _)| i);
        blocks.push(&body[..end]);
    }
    blocks
}

/// The sorted function names declared inside the `extern "C" { ... }` blocks of preprocessed C++ `text`.
#[must_use]
pub fn declared_names(text: &str) -> Vec<String> {
    let mut names = BTreeSet::new();
    for block in c_blocks(text) {
        let mut depth = 0_i32;
        let mut start = 0;
        for (i, c) in block.char_indices() {
            depth += i32::from(c == '{') - i32::from(c == '}');
            if c == ';' && depth == 0 {
                names.extend(declared_name(&block[start..i]));
                start = i + 1;
            }
        }
    }
    names.into_iter().collect()
}

impl Toolkit {
    /// The reserved names under the ask's `reserved_names` record (`prelude`: the unit's include block) and the table's
    /// `reserved_names` record (`tool`, `args` with the places `{source}` and `{include:<tree>}`, `system_headers`).
    pub(crate) fn reserved_names(
        &self,
        machine: &Machine,
        prelude: &str,
        root: Option<&Path>,
    ) -> Done<Vec<String>> {
        let table = wire::need(&self.spec, "reserved_names", "the tool table")?;
        let tool_name = wire::text(table, "tool", "reserved_names")?;
        let tool = machine.tool(tool_name).ok_or_else(|| {
            Refusal::new(
                Kind::ToolAbsent,
                format!("reserved_names needs the tool {tool_name}"),
            )
        })?;
        let mut probe = prelude.to_string();
        for header in wire::texts(table, "system_headers", "reserved_names")? {
            let _ = writeln!(probe, "#include <{header}>");
        }
        let args = wire::texts(table, "args", "reserved_names")?;
        let key = sha256::hex(
            format!(
                "toolkit.reserved/2\0{}\0{}\0{probe}\0{}",
                tool.identity,
                machine.environment,
                args.join("\0")
            )
            .as_bytes(),
        );
        if let Some(hit) = MEMO
            .lock()
            .ok()
            .and_then(|m| m.as_ref().and_then(|m| m.get(&key).cloned()))
        {
            return Ok(hit);
        }
        let dir = scratch_dir()?;
        let names =
            declared_names(&self.preprocess(machine, tool, &args, &probe, root, dir.as_ref())?);
        if let Ok(mut memo) = MEMO.lock() {
            memo.get_or_insert_with(HashMap::new)
                .insert(key, names.clone());
        }
        Ok(names)
    }

    /// The preprocessed text of `probe` by the table's arguments.
    fn preprocess(
        &self,
        machine: &Machine,
        tool: &Tool,
        args: &[String],
        probe: &str,
        root: Option<&Path>,
        dir: &Path,
    ) -> Done<String> {
        let source = dir.join("reserved.cpp");
        std::fs::write(&source, probe).map_err(|e| Refusal::io("cannot write", &source, &e))?;
        let mut command = vec![tool.path.display().to_string()];
        for arg in args {
            let places = ProbePlaces {
                source: &source,
                object: None,
                output: None,
                includes: Includes::Served(root),
            };
            command.push(compile::fill(arg, &mut |place| {
                self.probe_place(machine, place, &places)
            })?);
        }
        let done = run::run(&command, &self.child_env(machine)?, 0, run::PROBE_SECONDS)?;
        if done.code != Some(0) {
            return Err(Refusal::new(
                Kind::ToolFailed,
                format!(
                    "the preprocess for reserved names failed\n$ {}\n{}\nran in {}; {}",
                    command.join(" "),
                    done.stderr,
                    dir.display(),
                    self.fix_of(machine, &command[0])
                ),
            ));
        }
        Ok(done.stdout)
    }
}

/// A private folder of one probe, removed with whatever the probe left in it when it is dropped.
pub(crate) struct ProbeDir(PathBuf);

impl ProbeDir {
    /// Makes the folder `path`, mode 0700, and only where there is none: a path that exists (planted, or made by another library of
    /// the process) is an error, never reused.
    fn create_named(path: &Path) -> std::io::Result<ProbeDir> {
        std::fs::DirBuilder::new().mode(0o700).create(path)?;
        Ok(ProbeDir(path.to_path_buf()))
    }
}

impl AsRef<Path> for ProbeDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for ProbeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A fresh private folder for one probe or witness, in the system's temporary folder, under a name nobody can foresee: the
/// witness is a program written there and run, so its folder must be new and out of reach of every other process and every other
/// copy of this crate in the same process (each backend library carries its own).
pub(crate) fn scratch_dir() -> Done<ProbeDir> {
    /// How many unpredictable names are tried before the temporary folder is given up on.
    const TRIES: usize = 16;
    for _ in 0..TRIES {
        let mut bytes = [0_u8; 16];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut source| std::io::Read::read_exact(&mut source, &mut bytes))
            .map_err(|e| Refusal::io("cannot read", Path::new("/dev/urandom"), &e))?;
        let name = bytes.iter().fold(String::new(), |mut text, b| {
            let _ = write!(text, "{b:02x}");
            text
        });
        let path = std::env::temp_dir().join(format!("toolkit-probe-{name}"));
        match ProbeDir::create_named(&path) {
            Ok(dir) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(Refusal::io("cannot create", &path, &e)),
        }
    }
    Err(Refusal::new(
        Kind::Io,
        format!(
            "no new folder could be made in {}",
            std::env::temp_dir().display()
        ),
    ))
}

/// The `names` of the answer as JSON.
#[must_use]
pub fn stated(names: &[String]) -> J {
    wire::strs(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarations_in_c_blocks_give_their_function_names() {
        let text = r#"
            int not_in_a_block(int);
            extern "C" {
              int abs(int);
              void *malloc(unsigned long) __attribute__((__malloc__(free, 1)));
              int (isnan)(double);
              typedef int foo_t;
              struct s { int a; int (*f)(int); };
              extern int __asm__("alias") weird(void);
              void exit(int) __THROW;
              double fma(double, double, double) __attribute__ ((const));
            }
            extern "C++" { int cpp_only(int); }
        "#;
        assert_eq!(
            declared_names(text),
            ["abs", "exit", "fma", "isnan", "malloc", "weird"]
        );
    }

    #[test]
    fn a_nested_block_is_read_on_its_own_and_a_statement_that_holds_a_brace_declares_nothing() {
        let text = "extern \"C\" { plain(int); extern \"C\" { inner(void); } after(void); }";
        assert_eq!(declared_names(text), ["inner", "plain"]);
    }

    /// Oracle: the folders a former numbering would have used (`toolkit-probe-<pid>-<n>`) are planted with a file in them, as a local
    /// attacker or a second library of the process would leave them; the scratch folder is none of them, is empty, and is private.
    #[test]
    fn a_probe_folder_is_new_private_and_never_one_that_was_there() {
        use std::os::unix::fs::PermissionsExt;
        let planted: Vec<PathBuf> = (0..64)
            .map(|n| std::env::temp_dir().join(format!("toolkit-probe-{}-{n}", std::process::id())))
            .collect();
        for folder in &planted {
            std::fs::create_dir_all(folder).unwrap();
            std::fs::write(folder.join("planted"), b"x").unwrap();
        }
        let (first, second) = (scratch_dir().unwrap(), scratch_dir().unwrap());
        let (a, b): (&Path, &Path) = (first.as_ref(), second.as_ref());
        let mode = std::fs::metadata(a).unwrap().permissions().mode() & 0o777;
        let empty = std::fs::read_dir(a).unwrap().count();
        for folder in &planted {
            assert!(
                folder.join("planted").is_file(),
                "a planted folder was touched"
            );
            std::fs::remove_dir_all(folder).unwrap();
        }
        assert_ne!(a, b);
        assert!(!planted.iter().any(|p| p == a || p == b));
        assert_eq!(empty, 0, "the folder held something that was there before");
        assert_eq!(mode, 0o700);
    }

    /// Oracle: a folder is made only where none is; a path that exists is refused and left as it was.
    #[test]
    fn a_folder_that_exists_is_refused_not_reused() {
        let parent =
            std::env::temp_dir().join(format!("toolkit-probe-parent-{}", std::process::id()));
        std::fs::create_dir_all(&parent).unwrap();
        let taken = parent.join("taken");
        std::fs::create_dir_all(&taken).unwrap();
        std::fs::write(taken.join("planted"), b"x").unwrap();
        assert!(ProbeDir::create_named(&taken).is_err());
        assert!(taken.join("planted").is_file());
        std::fs::remove_dir_all(&parent).unwrap();
    }

    /// Oracle: dropping the guard removes the folder with what the probe left in it.
    #[test]
    fn a_probe_folder_is_removed_when_its_guard_goes() {
        let dir = scratch_dir().unwrap();
        let path = PathBuf::from(AsRef::<Path>::as_ref(&dir));
        std::fs::write(path.join("left"), b"x").unwrap();
        drop(dir);
        assert!(!path.exists());
    }
}

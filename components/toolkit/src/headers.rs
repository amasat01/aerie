//! Serving an embedded header tree: the AERIE holds the bytes of the headers it compiles against (embedded at its own build);
//! a compile needs a folder. The tree is written once into a private folder named by its digest, so the same tree is the same
//! folder for every process, a changed tree is a new folder, and the digest is a key term that needs no walk of the files.
use crate::refusal::{Done, Refusal};
use aerie_record::store::Layout;
use codec::sha256;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Numbers the scratch folders of this copy of the crate. Every backend library carries its own copy and several are loaded into
/// one process, each counting from 0, so a scratch name also holds the address of this counter, which differs per copy.
static SCRATCH: AtomicU64 = AtomicU64::new(0);
/// The digests of the trees this process has asked for, by the address and length of each tree's file table: a tree is embedded
/// once and its table lives for the whole process, so its digest is computed on the first ask only.
static DIGESTS: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());
/// How many digests this process has computed, for the test that holds it to once per tree.
#[cfg(test)]
static DIGEST_RUNS: AtomicU64 = AtomicU64::new(0);
/// The file that marks a served folder as whole.
const WHOLE: &str = ".whole";

/// The digest of the files under `dir`: each file's path below `dir` and bytes, in path order. Reading a folder costs what its
/// files weigh, so it is asked only for a header folder a request names by path.
///
/// # Errors
/// Refuses a folder that cannot be read.
pub(crate) fn folder_digest(dir: &Path) -> Done<String> {
    let mut files = vec![];
    let mut pending = vec![dir.to_path_buf()];
    while let Some(folder) = pending.pop() {
        let entries = fs::read_dir(&folder).map_err(|e| Refusal::io("cannot read", &folder, &e))?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files.sort();
    let mut data = Vec::new();
    for path in files {
        let bytes = fs::read(&path).map_err(|e| Refusal::io("cannot read", &path, &e))?;
        data.extend_from_slice(
            path.strip_prefix(dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .as_bytes(),
        );
        data.push(0);
        data.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        data.extend_from_slice(&bytes);
    }
    Ok(sha256::hex(&data))
}

/// One header tree: a name (the place `{include:<name>}` in an argv template stands for its folder) and its files as
/// relative path and bytes.
#[derive(Clone, Copy, Debug)]
pub struct HeaderTree {
    /// The name of the tree.
    pub name: &'static str,
    /// The files: path relative to the tree's folder, and content.
    pub files: &'static [(&'static str, &'static [u8])],
}

impl HeaderTree {
    /// The digest of the tree: its file names and bytes in name order, computed on the first ask in this process.
    #[must_use]
    pub fn digest(&self) -> String {
        let key = (self.files.as_ptr() as usize, self.files.len());
        let mut known = DIGESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, _, held)) = known.iter().find(|(at, len, _)| (*at, *len) == key) {
            return held.clone();
        }
        let digest = self.compute_digest();
        known.push((key.0, key.1, digest.clone()));
        digest
    }

    /// The digest of the tree's files, walked.
    fn compute_digest(&self) -> String {
        #[cfg(test)]
        DIGEST_RUNS.fetch_add(1, Ordering::Relaxed);
        let mut order: Vec<&(&str, &[u8])> = self.files.iter().collect();
        order.sort_by_key(|f| f.0);
        let mut data = Vec::new();
        for (name, bytes) in order {
            data.extend_from_slice(name.as_bytes());
            data.push(0);
            data.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        sha256::hex(&data)
    }

    /// The folder of the tree under `root`, written on first use. Two askers serving the same tree at once (threads, processes,
    /// or the copies of this crate in different libraries) both write a private copy and one rename wins; the loser removes its own
    /// copy only and takes the folder the winner published.
    ///
    /// # Errors
    /// Refuses with a [`Refusal`](crate::refusal::Refusal) that names what is wrong with the request or the tool.
    pub fn serve(&self, root: &Path) -> Done<PathBuf> {
        let served = root.join("headers").join(self.digest());
        if served.join(WHOLE).is_file() && self.intact(&served) {
            return Ok(served);
        }
        Layout::new(root).marking(|| self.place(root, &served))
    }

    /// Writes the tree into `served` whole, or takes the folder a concurrent writer published (called inside the marking of the
    /// root).
    fn place(&self, root: &Path, served: &Path) -> Done<PathBuf> {
        let parent = root.join("headers");
        fs::create_dir_all(&parent).map_err(|e| Refusal::io("cannot create", &parent, &e))?;
        let scratch = parent.join(format!(
            ".tmp.{}.{:x}.{}",
            std::process::id(),
            std::ptr::addr_of!(SCRATCH) as usize,
            SCRATCH.fetch_add(1, Ordering::Relaxed)
        ));
        let written = self.write(&scratch).and_then(|()| {
            fs::write(scratch.join(WHOLE), "")
                .map_err(|e| Refusal::io("cannot write", &scratch, &e))
        });
        let moved = written.and_then(|()| match fs::rename(&scratch, served) {
            Ok(()) => Ok(()),
            Err(_) if served.join(WHOLE).is_file() && self.intact(served) => Ok(()),
            Err(_) if served.exists() => Self::replace(&scratch, served),
            Err(e) => Err(Refusal::io("cannot publish", served, &e)),
        });
        let _ = fs::remove_dir_all(&scratch);
        moved.map(|()| served.to_path_buf())
    }

    /// Whether the folder `dir` holds exactly the files and bytes of the tree: a served folder is read on every use, as a slot of the
    /// store is, so a header edited, cut short or added after it was written is found and not compiled against.
    fn intact(&self, dir: &Path) -> bool {
        let mut seen = 0_usize;
        let mut pending = vec![dir.to_path_buf()];
        while let Some(folder) = pending.pop() {
            let Ok(entries) = fs::read_dir(&folder) else {
                return false;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                } else if path != dir.join(WHOLE) {
                    seen += 1;
                }
            }
        }
        seen == self.files.len()
            && self
                .files
                .iter()
                .all(|(name, bytes)| fs::read(dir.join(name)).is_ok_and(|held| held == *bytes))
    }

    /// Puts the written copy `scratch` in the place of the damaged folder `served`: the damaged one is moved aside, then removed.
    fn replace(scratch: &Path, served: &Path) -> Done<()> {
        let aside = scratch.with_extension("damaged");
        // another asker may have repaired it first: then the rename below finds a whole folder or fails by name
        if fs::rename(served, &aside).is_ok() {
            let _ = fs::remove_dir_all(&aside);
        }
        fs::rename(scratch, served).map_err(|e| Refusal::io("cannot publish", served, &e))
    }

    /// Writes every file of the tree under `dir`; a path that leaves the folder is refused.
    fn write(&self, dir: &Path) -> Done<()> {
        for (name, bytes) in self.files {
            let relative = Path::new(name);
            if relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
            {
                return Err(Refusal::bad(format!(
                    "header tree {}: the path {name:?} leaves its folder",
                    self.name
                )));
            }
            let path = dir.join(relative);
            if let Some(up) = path.parent() {
                fs::create_dir_all(up).map_err(|e| Refusal::io("cannot create", up, &e))?;
            }
            fs::write(&path, bytes).map_err(|e| Refusal::io("cannot write", &path, &e))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TREE: HeaderTree = HeaderTree {
        name: "aether",
        files: &[
            ("aether/a.h", b"#define A 1\n"),
            ("plugin/b.h", b"#define B 2\n"),
        ],
    };

    fn root(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("toolkit-headers-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_served_tree_holds_its_files_and_is_named_by_its_digest() {
        let r = root("serve");
        let folder = TREE.serve(&r).unwrap();
        assert!(folder.ends_with(TREE.digest()));
        assert_eq!(
            fs::read(folder.join("plugin/b.h")).unwrap(),
            b"#define B 2\n"
        );
        assert_eq!(TREE.serve(&r).unwrap(), folder);
    }

    #[test]
    fn many_threads_serving_one_tree_at_once_all_get_the_whole_folder() {
        // Threads of one copy of the crate exercise the per-call counter and the lost rename; the per-copy part of the name
        // needs several libraries and cannot be run inside one crate.
        let r = root("threads");
        let folders: Vec<PathBuf> = std::thread::scope(|scope| {
            let running: Vec<_> = (0..16)
                .map(|_| scope.spawn(|| TREE.serve(&r).unwrap()))
                .collect();
            running.into_iter().map(|t| t.join().unwrap()).collect()
        });
        for folder in &folders {
            assert_eq!(folder, &folders[0]);
            assert_eq!(
                fs::read(folder.join("aether/a.h")).unwrap(),
                b"#define A 1\n"
            );
            assert!(folder.join(WHOLE).is_file());
        }
        let left: Vec<_> = fs::read_dir(r.join("headers"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp."))
            .collect();
        assert!(left.is_empty(), "scratch folders left behind: {left:?}");
    }

    #[test]
    fn a_changed_file_is_a_changed_digest() {
        let other = HeaderTree {
            name: "aether",
            files: &[
                ("aether/a.h", b"#define A 2\n"),
                ("plugin/b.h", b"#define B 2\n"),
            ],
        };
        assert_ne!(other.digest(), TREE.digest());
    }

    #[test]
    fn a_path_that_leaves_the_folder_is_refused() {
        let bad = HeaderTree {
            name: "evil",
            files: &[("../x.h", b"")],
        };
        assert!(bad
            .serve(&root("bad"))
            .unwrap_err()
            .message
            .contains("leaves its folder"));
    }

    /// Oracle: the embedded bytes are the truth; a served folder that was edited, cut short or given a file that is none of the
    /// tree's is the tree again at the next use.
    #[test]
    fn a_served_folder_that_no_longer_holds_the_tree_is_served_again_whole() {
        let r = root("damaged");
        let folder = TREE.serve(&r).unwrap();
        fs::write(folder.join("aether/a.h"), b"#define A 666\n").unwrap();
        fs::write(folder.join("aether/stray.h"), b"#define S 1\n").unwrap();
        assert_eq!(TREE.serve(&r).unwrap(), folder);
        assert_eq!(
            fs::read(folder.join("aether/a.h")).unwrap(),
            b"#define A 1\n"
        );
        assert!(!folder.join("aether/stray.h").exists());
        fs::write(folder.join("plugin/b.h"), b"").unwrap();
        TREE.serve(&r).unwrap();
        assert_eq!(
            fs::read(folder.join("plugin/b.h")).unwrap(),
            b"#define B 2\n"
        );
    }
    #[test]
    fn the_digest_of_a_tree_is_computed_once_for_the_life_of_the_process() {
        static ONCE: HeaderTree = HeaderTree {
            name: "once",
            files: &[("once/a.h", b"a" as &[u8]), ("once/b.h", b"b" as &[u8])],
        };
        let before = DIGEST_RUNS.load(Ordering::Relaxed);
        let first = ONCE.digest();
        assert_eq!(ONCE.digest(), first);
        assert_eq!(ONCE.digest(), first);
        assert_eq!(DIGEST_RUNS.load(Ordering::Relaxed) - before, 1);
    }
}

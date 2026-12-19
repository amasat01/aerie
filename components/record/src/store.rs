//! The store of builds under the root a front end passes: where unit and link slots, published builds, served header trees
//! and job slots sit; the publish of a build into its folder, its read-back and the reset of the whole layout.
//!
//! A build is published whole or not at all: its files are written into a private sibling of its folder, which is then
//! renamed into place. A second publisher of one key finds the folder present and answers it; a folder whose files no longer
//! match their digests is refused on read-back by name and replaced by the next publish.
use crate::description::{Built, Description};
use crate::json::{emit, quote};
use crate::refusal::{not_json, Refusal};
use codec::json::{parse, J};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The record a published build holds.
const RECORD: &str = "published.json";
/// The folders of the layout: the only ones a reset removes.
const LAYOUT: [&str; 4] = ["units", "builds", "headers", "jobs"];
/// The marker the first publish under a root writes there: a root without it is not a store this library wrote, and reset
/// removes nothing under it.
const MARKER: &str = "store.json";
/// The marker's content: the store's format word and its version.
const MARKER_TEXT: &str = r#"{"format":"aerie-store","version":1}"#;

/// The folders of the store under one root.
#[derive(Debug, Clone)]
pub struct Layout {
    /// The root the front end passes.
    root: PathBuf,
}

impl Layout {
    /// The layout under `root`.
    #[must_use]
    pub fn new(root: &Path) -> Self {
        Layout {
            root: root.to_path_buf(),
        }
    }

    /// The folder of unit and link slots (the toolkit's store keeps its slots under it).
    #[must_use]
    pub fn units(&self) -> PathBuf {
        self.root.join("units")
    }

    /// The folder of the build published under `key`.
    #[must_use]
    pub fn build(&self, key: &str) -> PathBuf {
        self.root.join("builds").join(key)
    }

    /// The folder of served header trees.
    #[must_use]
    pub fn headers(&self) -> PathBuf {
        self.root.join("headers")
    }

    /// The store whose build folder `folder` is, when `folder` is `<root>/builds/<key>` (a folder a front end chose
    /// elsewhere belongs to no store).
    fn of_build(folder: &Path) -> Option<Layout> {
        let builds = folder.parent()?;
        let root = builds.parent()?;
        (Layout::new(root).build(&folder.file_name()?.to_string_lossy()) == folder)
            .then(|| Layout::new(root))
    }

    /// Marks the root as a store this library wrote, when it may: a root that already holds a marker stays marked, a root that
    /// holds none of the layout folders is marked now (before the caller creates one, so a second first writer finds the
    /// marker), and a root that already held a layout folder is used but never marked. The marker is written create-new, so
    /// two first writers leave one marker; it is never taken back. A link named like the marker, dangling or not, is
    /// somebody else's and is refused by name, never written through.
    fn claim(&self) -> Result<(), Refusal> {
        let marker = self.root.join(MARKER);
        match std::fs::symlink_metadata(&marker) {
            Ok(held) if held.file_type().is_symlink() => {
                return Err(Refusal::bad_request(format!(
                    "{} is a link, so this library does not write its store marker through it; remove the link or choose another cache folder",
                    marker.display()
                )))
            }
            // a file of the marker's name that this library did not write is the user's: it is never replaced
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(Refusal::io(&marker.display().to_string(), &e)),
        }
        if LAYOUT.iter().any(|name| self.root.join(name).exists()) {
            return Ok(());
        }
        std::fs::create_dir_all(&self.root)
            .map_err(|e| Refusal::io(&self.root.display().to_string(), &e))?;
        let created = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&marker);
        match created {
            Ok(mut file) => file
                .write_all(MARKER_TEXT.as_bytes())
                .map_err(|e| Refusal::io(&marker.display().to_string(), &e)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
            Err(e) => Err(Refusal::io(&marker.display().to_string(), &e)),
        }
    }

    /// Runs `entry`, the one call of a writer that is about to create a folder of the layout under the root, as the marking
    /// rule says: the root is claimed first (see `claim`) and stays marked whatever `entry` answers. Every writer of the
    /// layout, the publisher and the build door alike, calls this and nothing else.
    ///
    /// # Errors
    /// The refusal of the claim, or the error `entry` answers.
    pub fn marking<T, E: From<Refusal>>(
        &self,
        entry: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.claim()?;
        entry()
    }

    /// The folder of job slots.
    #[must_use]
    pub fn jobs(&self) -> PathBuf {
        self.root.join("jobs")
    }
}

/// One unit of a published build.
#[derive(Debug, Clone)]
pub struct UnitRecord {
    /// The unit's name.
    pub name: String,
    /// The SHA-256 of the unit's description as written here.
    pub digest: String,
    /// The unit's description, with the build members of each target it was built for.
    pub description: Description,
}

/// The record of a published build (`published.json`).
#[derive(Debug, Clone)]
pub struct BuildRecord {
    /// The build's key.
    pub key: String,
    /// The file name of the set library in the folder.
    pub library: String,
    /// The backend whose runtime loads the build.
    pub loads: String,
    /// Every unit of the build, in the answer's order.
    pub units: Vec<UnitRecord>,
    /// Every file of the folder but the record, with its SHA-256, sorted by name.
    pub files: Vec<(String, String)>,
}

impl BuildRecord {
    /// The record as JSON text: `{"key", "library", "loads", "units": [{"name", "digest", "description"}], "files": {name:
    /// sha256}}`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let text = |t: &str| J::Str(t.to_string().into());
        let units = self
            .units
            .iter()
            .map(|u| {
                J::Obj(
                    vec![
                        ("name".into(), text(&u.name)),
                        ("digest".into(), text(&u.digest)),
                        ("description".into(), u.description.to_value()),
                    ]
                    .into(),
                )
            })
            .collect();
        let files = self
            .files
            .iter()
            .map(|(n, d)| (n.clone().into(), text(d)))
            .collect();
        emit(&J::Obj(
            vec![
                ("key".into(), text(&self.key)),
                ("library".into(), text(&self.library)),
                ("loads".into(), text(&self.loads)),
                ("units".into(), J::Arr(units)),
                ("files".into(), J::Obj(files)),
            ]
            .into(),
        ))
    }

    /// The record `text` states.
    ///
    /// # Errors
    /// A sentence naming the member that is absent or of another kind, or the unit whose description is refused.
    pub fn from_json(text: &str) -> Result<BuildRecord, Refusal> {
        let value = parse(text).map_err(|why| not_json("build record", &why))?;
        crate::json::once(&value, "the build record")?;
        let bad = |what: &str| {
            Refusal::bad_request(format!(
                "the build record's {what} is absent or of another kind"
            ))
        };
        let text_at = |v: &J, m: &str| {
            v.get(m)
                .and_then(J::str)
                .map(str::to_string)
                .ok_or_else(|| bad(m))
        };
        let Some(J::Arr(units)) = value.get("units") else {
            return Err(bad("units"));
        };
        let units = units
            .iter()
            .map(|u| {
                let description = Description::from_value(
                    u.get("description").ok_or_else(|| bad("description"))?,
                )?;
                Ok(UnitRecord {
                    name: text_at(u, "name")?,
                    digest: text_at(u, "digest")?,
                    description,
                })
            })
            .collect::<Result<_, Refusal>>()?;
        let Some(J::Obj(files)) = value.get("files") else {
            return Err(bad("files"));
        };
        let files = files
            .iter()
            .map(|(name, digest)| {
                Ok((
                    name.to_string(),
                    digest.str().ok_or_else(|| bad("files"))?.to_string(),
                ))
            })
            .collect::<Result<_, Refusal>>()?;
        Ok(BuildRecord {
            key: text_at(&value, "key")?,
            library: text_at(&value, "library")?,
            loads: text_at(&value, "loads")?,
            units,
            files,
        })
    }
}

/// Where a file of a published build comes from.
#[derive(Debug)]
enum Origin {
    /// Copied from a path a build or the link wrote.
    Copy(PathBuf),
    /// A link to the set library, by which a runtime opens a unit by its name.
    Library,
}

/// What a publish writes, decided from its inputs before anything is written.
#[derive(Debug)]
struct Draft {
    /// The record, its files not yet digested.
    record: BuildRecord,
    /// Each file but the record, with its origin; the library is first.
    files: Vec<(String, Origin)>,
}

/// Publishes the build `inputs` states (`{"key", "name", "answer", "builds", "link"}`: the key, the library's file stem, the
/// merged answer, the build answer of each of its build calls in order, the link's answer) into `folder`, and answers the
/// build record. A folder that already holds a whole build is answered as it is: nothing is written.
///
/// # Errors
/// A sentence naming the member of `inputs` that is refused; an `io` refusal naming the folder or file that could not be
/// written, or a present folder that holds other files.
pub fn publish(inputs: &str, folder: &Path) -> Result<String, Refusal> {
    let draft = Draft::of(inputs)?;
    let store = Layout::of_build(folder);
    match &store {
        Some(store) => store.marking(|| place(draft, folder, Some(store))),
        None => place(draft, folder, None),
    }
}

/// Writes `draft` into `folder` whole, or answers the whole build already there.
fn place(draft: Draft, folder: &Path, store: Option<&Layout>) -> Result<String, Refusal> {
    if let Some(answer) = present(folder)? {
        return held(&draft.record.key, folder, answer, store);
    }
    let parent = folder.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| Refusal::io(&parent.display().to_string(), &e))?;
    let private = sibling(folder, "part");
    let key = draft.record.key.clone();
    let written = draft.write(&private);
    // another publisher may have placed the folder (and removed this one's private folder as a leftover) meanwhile
    let placed = written.and_then(|_| {
        std::fs::rename(&private, folder).or_else(|e| match present(folder)? {
            Some(_) => Ok(()),
            None => std::fs::rename(&private, folder)
                .map_err(|_| Refusal::io(&folder.display().to_string(), &e)),
        })
    });
    if private.exists() {
        let _ = std::fs::remove_dir_all(&private);
    }
    if let Err(why) = placed {
        return match present(folder)? {
            Some(answer) => held(&key, folder, answer, store),
            None => Err(why),
        };
    }
    clear_left(folder, store);
    published(folder)
}

/// The `answer` of the build `folder` holds, when that build is the one of `key`.
///
/// # Errors
/// An `io` refusal naming both keys when the folder holds another build.
fn held(
    key: &str,
    folder: &Path,
    answer: String,
    store: Option<&Layout>,
) -> Result<String, Refusal> {
    let present = BuildRecord::from_json(&answer)?.key;
    if present != key {
        return Err(io(format!(
            "{}: holds the build {present}, not {key}; publish into another folder",
            folder.display()
        )));
    }
    clear_left(folder, store);
    Ok(answer)
}

/// Removes the private folders publishes of `folder`'s key left beside it (a killed publish leaves one), when `folder`
/// is in a store; a folder a front end chose elsewhere is left as it is.
fn clear_left(folder: &Path, store: Option<&Layout>) {
    let (Some(_), Some(parent), Some(name)) = (store, folder.parent(), folder.file_name()) else {
        return;
    };
    let prefix = format!(".{}.", name.to_string_lossy());
    for entry in std::fs::read_dir(parent).into_iter().flatten().flatten() {
        let left = entry.file_name().to_string_lossy().into_owned();
        if left.starts_with(&prefix) && entry.path().extension().is_some_and(|e| e == "part") {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// The record of the whole build `folder` holds, after checking every file against its digest.
///
/// # Errors
/// An `io` refusal: `<folder>: holds no published.json`, `<folder>: published.json is not a build record; build again`, `<folder>:
/// <file> does not match its digest; build again`.
pub fn published(folder: &Path) -> Result<String, Refusal> {
    let at = folder.display();
    let text = match std::fs::read_to_string(folder.join(RECORD)) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(io(format!("{at}: holds no {RECORD}")))
        }
        Err(e) => return Err(Refusal::io(&format!("{at}: {RECORD}"), &e)),
    };
    let record = BuildRecord::from_json(&text)
        .map_err(|_| io(format!("{at}: {RECORD} is not a build record; build again")))?;
    for (name, digest) in &record.files {
        let read = std::fs::read(folder.join(name)).map(|bytes| codec::sha256::hex(&bytes));
        if read.ok().as_ref() != Some(digest) {
            return Err(io(format!(
                "{at}: {name} does not match its digest; build again"
            )));
        }
    }
    Ok(text)
}

/// Removes every folder of the layout under `root` (`units`, `builds`, `headers`, `jobs`) and answers `{"removed": [names,
/// sorted]}`. Everything else under the root is kept.
///
/// # Errors
/// An `io` refusal naming the folder that could not be read or removed.
pub fn reset(root: &Path) -> Result<String, Refusal> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(removed_answer(vec![])),
        Err(e) => return Err(Refusal::io(&root.display().to_string(), &e)),
    };
    let marker = root.join(MARKER);
    let linked = std::fs::symlink_metadata(&marker).is_ok_and(|held| held.file_type().is_symlink());
    if !linked && !marker.exists() {
        return Err(Refusal::bad_request(format!(
            "{} holds no {MARKER}, so it is not a store this library wrote and nothing was removed; delete an old cache folder by hand",
            root.display()
        )));
    }
    if linked || std::fs::read(&marker).ok().as_deref() != Some(MARKER_TEXT.as_bytes()) {
        return Err(Refusal::bad_request(format!(
            "{} holds a {MARKER} this library did not write, so it is not a store this library wrote and nothing was removed; delete an old cache folder by hand",
            root.display()
        )));
    }
    let mut removed = vec![];
    for entry in entries {
        let entry = entry.map_err(|e| Refusal::io(&root.display().to_string(), &e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if LAYOUT.contains(&name.as_str()) && entry.path().is_dir() {
            std::fs::remove_dir_all(entry.path())
                .map_err(|e| Refusal::io(&entry.path().display().to_string(), &e))?;
            removed.push(name);
        }
    }
    removed.sort();
    Ok(removed_answer(removed))
}

/// The answer of a reset that removed the folders `removed`.
fn removed_answer(removed: Vec<String>) -> String {
    emit(&J::Obj(
        vec![(
            "removed".into(),
            J::Arr(removed.into_iter().map(|r| J::Str(r.into())).collect()),
        )]
        .into(),
    ))
}

/// An `io` refusal of the store with the sentence `message`.
fn io(message: String) -> Refusal {
    Refusal {
        kind: crate::refusal::Kind::Io,
        message,
    }
}

/// A private sibling of `folder` no other publisher, thread or process, names: `.<folder name>.<process>.<count>.<what>`.
fn sibling(folder: &Path, what: &str) -> PathBuf {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let name = folder
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    folder.with_file_name(format!(".{name}.{}.{count}.{what}", std::process::id()))
}

/// The answer of the whole build `folder` holds, or none: when there is no folder, an empty one, or a damaged build whose
/// every entry is a file a build writes (both removed here so that a publish can place its own).
///
/// # Errors
/// An `io` refusal naming the first entry a build does not write (a folder, or a file the record does not list): nothing
/// is moved or removed.
fn present(folder: &Path) -> Result<Option<String>, Refusal> {
    let at = folder.display().to_string();
    let entries = match std::fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Refusal::io(&at, &e)),
    };
    if let Ok(answer) = published(folder) {
        return Ok(Some(answer));
    }
    let mut own = vec![RECORD.to_string()];
    if let Ok(record) = std::fs::read_to_string(folder.join(RECORD))
        .map_err(|_| ())
        .and_then(|t| BuildRecord::from_json(&t).map_err(|_| ()))
    {
        own.extend(record.files.into_iter().map(|(name, _)| name));
    }
    let mut found = vec![];
    for entry in entries {
        let entry = entry.map_err(|e| Refusal::io(&at, &e))?;
        let is_folder = entry
            .file_type()
            .map_err(|e| Refusal::io(&at, &e))?
            .is_dir();
        found.push((entry.file_name().to_string_lossy().into_owned(), is_folder));
    }
    found.sort();
    if let Some((name, _)) = found
        .iter()
        .find(|(name, is_folder)| *is_folder || !own.contains(name))
    {
        return Err(io(format!(
            "{at}: holds {}, which a build does not write; nothing was moved or removed: publish into another folder",
            quote(name)
        )));
    }
    if found.is_empty() {
        std::fs::remove_dir(folder).map_err(|e| Refusal::io(&at, &e))?;
        return Ok(None);
    }
    let aside = sibling(folder, "damaged");
    // a rename that fails means another publisher moved it first; either way the damaged build leaves the place
    if std::fs::rename(folder, &aside).is_ok() {
        let _ = std::fs::remove_dir_all(&aside);
    }
    Ok(None)
}

/// Whether `name` names a file inside a folder and nothing else: not empty, no separator, not hidden.
fn plain(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', '\0'])
}

impl Draft {
    /// The draft of the publish `inputs` states; nothing is read from disk.
    fn of(inputs: &str) -> Result<Draft, Refusal> {
        let value = parse(inputs).map_err(|why| not_json("publish inputs", &why))?;
        let bad = |what: &str| {
            Refusal::bad_request(format!(
                "the publish inputs' {what} is absent or of another kind"
            ))
        };
        let text_at = |v: &J, m: &str| {
            v.get(m)
                .and_then(J::str)
                .map(str::to_string)
                .ok_or_else(|| bad(m))
        };
        let name = text_at(&value, "name")?;
        if !plain(&name) {
            return Err(Refusal::bad_request(format!(
                "the library name {} is not a plain file name",
                quote(&name)
            )));
        }
        let linked = PathBuf::from(text_at(
            value.get("link").ok_or_else(|| bad("link"))?,
            "library",
        )?);
        let suffix = linked
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default();
        let library = format!("{name}{suffix}");
        let answer = value.get("answer").ok_or_else(|| bad("answer"))?;
        let mut units = answered_units(answer)?;
        let loads = one_loader(&units)?;
        let calls = answer.get("builds").map_or(&[][..], J::arr);
        let Some(J::Arr(builds)) = value.get("builds") else {
            return Err(bad("builds"));
        };
        if calls.len() != builds.len() {
            return Err(Refusal::bad_request(format!(
                "the publish inputs state {} build answers for {} build calls of the answer",
                builds.len(),
                calls.len()
            )));
        }
        let mut files = vec![(library.clone(), Origin::Copy(linked))];
        for (call, build) in calls.iter().zip(builds.iter()) {
            let unit = built_unit(&mut units, call, build)?;
            let link = format!("{unit}{suffix}");
            let source = build
                .get("source")
                .and_then(J::str)
                .ok_or_else(|| bad("build's source"))?;
            let path = build
                .get("files")
                .and_then(|f| f.get(source))
                .and_then(J::str)
                .ok_or_else(|| bad("build's source file"))?;
            if !plain(source) {
                return Err(Refusal::bad_request(format!(
                    "the source name {} is not a plain file name",
                    quote(source)
                )));
            }
            if link != library {
                add(&mut files, link, Origin::Library)?;
            }
            add(
                &mut files,
                source.to_string(),
                Origin::Copy(PathBuf::from(path)),
            )?;
        }
        for unit in &mut units {
            unit.digest = codec::sha256::hex(unit.description.to_json().as_bytes());
        }
        let key = text_at(&value, "key")?;
        Ok(Draft {
            record: BuildRecord {
                key,
                library,
                loads,
                units,
                files: vec![],
            },
            files,
        })
    }

    /// Writes every file and the record into the new folder `folder` and answers the record.
    fn write(mut self, folder: &Path) -> Result<String, Refusal> {
        let at = |name: &str| folder.join(name).display().to_string();
        std::fs::create_dir(folder).map_err(|e| Refusal::io(&folder.display().to_string(), &e))?;
        let mut library_digest = String::new();
        for (name, origin) in &self.files {
            let digest = match origin {
                Origin::Copy(from) => {
                    let bytes = std::fs::read(from)
                        .map_err(|e| Refusal::io(&from.display().to_string(), &e))?;
                    std::fs::write(folder.join(name), &bytes)
                        .map_err(|e| Refusal::io(&at(name), &e))?;
                    codec::sha256::hex(&bytes)
                }
                Origin::Library => {
                    std::os::unix::fs::symlink(&self.record.library, folder.join(name))
                        .map_err(|e| Refusal::io(&at(name), &e))?;
                    library_digest.clone()
                }
            };
            if *name == self.record.library {
                library_digest.clone_from(&digest);
            }
            self.record.files.push((name.clone(), digest));
        }
        self.record.files.sort();
        let text = self.record.to_json();
        std::fs::write(folder.join(RECORD), &text).map_err(|e| Refusal::io(&at(RECORD), &e))?;
        Ok(text)
    }
}

/// The units the merged answer `answer` states, each with its name and description, in the answer's order.
fn answered_units(answer: &J) -> Result<Vec<UnitRecord>, Refusal> {
    let bad = |what: &str| {
        Refusal::bad_request(format!(
            "the publish inputs' {what} is absent or of another kind"
        ))
    };
    answer
        .get("units")
        .map_or(&[][..], J::arr)
        .iter()
        .map(|u| {
            let name = u
                .get("meta")
                .and_then(|m| m.get("name"))
                .and_then(J::str)
                .ok_or_else(|| bad("answer's unit name"))?;
            let description = Description::from_value(
                u.get("description")
                    .ok_or_else(|| bad("answer's unit description"))?,
            )?;
            Ok(UnitRecord {
                name: name.to_string(),
                digest: String::new(),
                description,
            })
        })
        .collect::<Result<Vec<_>, Refusal>>()
}

/// The one backend that loads every unit of `units`.
fn one_loader(units: &[UnitRecord]) -> Result<String, Refusal> {
    let Some(first) = units.first() else {
        return Err(Refusal::bad_request(
            "the publish inputs' answer states no unit",
        ));
    };
    if let Some(other) = units
        .iter()
        .find(|u| u.description.loads != first.description.loads)
    {
        return Err(Refusal::bad_request(format!(
            "the units {} and {} are loaded by {} and {}; the units of one build are loaded by one backend",
            quote(&first.name),
            quote(&other.name),
            quote(&first.description.loads),
            quote(&other.description.loads)
        )));
    }
    Ok(first.description.loads.clone())
}

/// Adds what the build answer `build` of the build call `call` made to the description of its unit, and names the unit.
fn built_unit(units: &mut [UnitRecord], call: &J, build: &J) -> Result<String, Refusal> {
    let bad = |what: &str| {
        Refusal::bad_request(format!(
            "the publish inputs' {what} is absent or of another kind"
        ))
    };
    let name = call
        .get("unit")
        .and_then(J::str)
        .ok_or_else(|| bad("build call's unit"))?;
    let ask = call.get("ask").ok_or_else(|| bad("build call's ask"))?;
    let target = ask
        .get("key")
        .and_then(J::str)
        .ok_or_else(|| bad("build call's key"))?;
    let machine = ask
        .get("machine")
        .and_then(J::str)
        .and_then(|text| parse(text).ok())
        .ok_or_else(|| bad("build call's machine (the text of a machine answer)"))?;
    let unit = units.iter_mut().find(|u| u.name == name).ok_or_else(|| {
        Refusal::bad_request(format!(
            "the build call of unit {} names no unit of the answer",
            quote(name)
        ))
    })?;
    let Some((_, entry)) = unit
        .description
        .targets
        .iter_mut()
        .find(|(id, _)| id == target)
    else {
        return Err(Refusal::bad_request(format!(
            "the build of unit {} is for target {}, which its description does not state",
            quote(name),
            quote(target)
        )));
    };
    let member = |m: &str| build.get(m).cloned().unwrap_or(J::Null);
    entry.built = Some(Built {
        format: build
            .get("format")
            .and_then(J::str)
            .ok_or_else(|| bad("build's format"))?
            .to_string(),
        figures: member("figures"),
        measured: member("launch"),
        stated: machine.get("stated").cloned().unwrap_or(J::Null),
    });
    Ok(name.to_string())
}

/// Adds the file `name` once: a second file of one name is refused unless it is the same link or the same copy.
fn add(files: &mut Vec<(String, Origin)>, name: String, origin: Origin) -> Result<(), Refusal> {
    match files.iter().find(|(n, _)| *n == name) {
        None => {
            files.push((name, origin));
            Ok(())
        }
        Some((_, Origin::Library)) if matches!(origin, Origin::Library) => Ok(()),
        Some((_, Origin::Copy(path))) if matches!(&origin, Origin::Copy(other) if other == path) => {
            Ok(())
        }
        Some(_) => Err(Refusal::bad_request(format!(
            "the file {} is published twice",
            quote(&name)
        ))),
    }
}

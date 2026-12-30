//! The store of builds under the root a front end passes: where unit and link slots, published builds, served header trees
//! and job slots sit; the publish of a build into its folder, its read-back and the reset of the whole layout.
//!
//! A build is published whole or not at all: its files are written into a private sibling of its place, `<root>/builds/<key>/`,
//! which is then renamed into place. A second publisher of one key finds the place present and answers it; a place whose files
//! no longer match their digests is refused on read-back by name and replaced by the next publish. The root is either a store
//! (`where: "store"`, marked) or a work folder the user names (`where: "folder"`, never marked), which also holds `names/`: one
//! entry per unit name, written by a sibling and a rename, stating which build last published that name. Two builds never
//! meet in a place, so a work folder holds many builds. Nothing in a work folder is deleted but one thing: a place of the key
//! being published that is damaged (a file changed or missing) is replaced by the publish, as it is under the cache.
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
    /// The file of the place that holds the unit's image, for a unit one of whose targets makes an image; `None` for a unit
    /// without one (its entry in `published.json` then has no `image_file` member).
    pub image: Option<String>,
}

/// The record of a published build (`published.json`).
#[derive(Debug, Clone)]
pub struct BuildRecord {
    /// The build's key.
    pub key: String,
    /// The file name of the set library in the folder.
    pub library: String,
    /// The backend whose runtime loads the build, as a user reads its name.
    pub loads: String,
    /// Every unit of the build, in the answer's order.
    pub units: Vec<UnitRecord>,
    /// Every file of the folder but the record, with its SHA-256, sorted by name.
    pub files: Vec<(String, String)>,
}

impl BuildRecord {
    /// The record as JSON text: `{"key", "library", "loads", "units": [{"name", "digest", "description", "image_file"}], "files":
    /// {name: sha256}}`, where `image_file` is present only for a unit that has an image.
    #[must_use]
    pub fn to_json(&self) -> String {
        let text = |t: &str| J::Str(t.to_string().into());
        let units = self
            .units
            .iter()
            .map(|u| {
                let mut members = vec![
                    ("name".into(), text(&u.name)),
                    ("digest".into(), text(&u.digest)),
                    ("description".into(), u.description.to_value()),
                ];
                if let Some(image) = &u.image {
                    members.push(("image_file".into(), text(image)));
                }
                J::Obj(members.into())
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
                let image = match u.get("image_file") {
                    None | Some(J::Null) => None,
                    Some(J::Str(file)) => {
                        require_plain("image_file", file)?;
                        Some(file.to_string())
                    }
                    Some(_) => return Err(bad("image_file")),
                };
                Ok(UnitRecord {
                    name: text_at(u, "name")?,
                    digest: text_at(u, "digest")?,
                    description,
                    image,
                })
            })
            .collect::<Result<Vec<UnitRecord>, Refusal>>()?;
        let Some(J::Obj(files)) = value.get("files") else {
            return Err(bad("files"));
        };
        let files = files
            .iter()
            .map(|(name, digest)| {
                require_plain("files", name)?;
                Ok((
                    name.to_string(),
                    digest.str().ok_or_else(|| bad("files"))?.to_string(),
                ))
            })
            .collect::<Result<Vec<(String, String)>, Refusal>>()?;
        for unit in &units {
            if let Some(image) = &unit.image {
                if !files.iter().any(|(name, _)| name == image) {
                    return Err(Refusal::bad_request(format!(
                        "the build record's image_file {} of unit {} is not among its files",
                        quote(image),
                        quote(&unit.name)
                    )));
                }
            }
        }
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

/// Which build a read asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ask {
    /// No build named: the folder's one build.
    Any,
    /// The build of this key.
    Key(String),
    /// The build that last published this unit name.
    Unit(String),
}

impl Ask {
    /// The ask `text` states: `{"key": <key>|null, "unit": <name>|null}`, at most one of them given; `{}` asks for the
    /// folder's one build.
    ///
    /// # Errors
    /// A sentence naming the member that is not `key` or `unit` or is of another kind, or saying both are given.
    pub fn of(text: &str) -> Result<Ask, Refusal> {
        let value = parse(text).map_err(|why| not_json("published ask", &why))?;
        let J::Obj(members) = &value else {
            return Err(Refusal::bad_request(
                "the published ask is not an object of the members 'key' and 'unit'".to_string(),
            ));
        };
        let mut asked = (None, None);
        for (name, member) in members.iter() {
            let slot = match &**name {
                "key" => &mut asked.0,
                "unit" => &mut asked.1,
                other => {
                    return Err(Refusal::bad_request(format!(
                        "the published ask states '{other}'; its members are 'key' and 'unit'"
                    )))
                }
            };
            *slot = match member {
                J::Null => None,
                J::Str(t) => Some(t.to_string()),
                _ => {
                    return Err(Refusal::bad_request(format!(
                        "the published ask's '{name}' is absent or of another kind"
                    )))
                }
            };
        }
        match asked {
            (Some(_), Some(_)) => Err(Refusal::bad_request(
                "the published ask names a key and a unit; give at most one".to_string(),
            )),
            (Some(key), None) if plain(&key) => Ok(Ask::Key(key)),
            (Some(key), None) => Err(Refusal::bad_request(format!(
                "the published ask's key {} is not a build key",
                quote(&key)
            ))),
            (None, Some(unit)) => Ok(Ask::Unit(unit)),
            (None, None) => Ok(Ask::Any),
        }
    }
}

/// Publishes the build `inputs` states (`{"where", "key", "name", "answer", "builds", "link"}`: the role of `root`, `"store"` or
/// `"folder"`, the key, the library's file stem, the merged answer, the build answer of each of its build calls in order,
/// the link's answer) into its place `<root>/builds/<key>`, and answers the build record with `"place"`. A place that already
/// holds the whole build is answered as it is: nothing is written of it. In a work folder the name entry of every unit of the
/// build then points at it, a repeat included.
///
/// # Errors
/// A sentence naming the member of `inputs` that is refused; an `io` refusal naming the folder or file that could not be
/// written, a place that holds other files, a name entry this library did not write, or a `root` that is a build's place.
pub fn publish(inputs: &str, root: &Path) -> Result<String, Refusal> {
    let (draft, role) = Draft::of(inputs)?;
    let key = draft.record.key.clone();
    let root = &absolute(root);
    // a build's place is no root, in either role: nothing is written into it
    if let Ok(text) = std::fs::read_to_string(root.join(RECORD)) {
        let held = BuildRecord::from_json(&text).map_or_else(|_| "?".to_string(), |r| r.key);
        return Err(io(format!(
            "{} is the place of the build {held}; build into the work folder, not into a build's place",
            root.display()
        )));
    }
    let folder = Layout::new(root).build(&key);
    match role {
        Role::Store => {
            let store = Layout::new(root);
            let record = store.marking(|| place(draft, &folder, Some(&store)))?;
            Ok(with_place(&record, &folder))
        }
        Role::Folder => {
            let names: Vec<String> = draft.record.units.iter().map(|u| u.name.clone()).collect();
            // a name entry this library did not write refuses the publish before anything is written
            for unit in &names {
                entry_of(root, unit)?;
            }
            let record = place(draft, &folder, None)?;
            for unit in &names {
                point(root, unit, &key)?;
            }
            Ok(with_place(&record, &folder))
        }
    }
}

/// Which kind of root a publish writes under.
#[derive(Debug, Clone, Copy)]
enum Role {
    /// The cache a front end names: marked, reset.
    Store,
    /// A folder the user names: never marked, never reset.
    Folder,
}

impl Role {
    /// The role the word `where` states: `store` or `folder`.
    fn of(word: &str) -> Result<Role, Refusal> {
        match word {
            "store" => Ok(Role::Store),
            "folder" => Ok(Role::Folder),
            other => Err(Refusal::bad_request(format!(
                "the publish inputs' where is {}; it is \"store\" or \"folder\"",
                quote(other)
            ))),
        }
    }
}

/// The record `text` with the member `"place"`: the folder of the build.
fn with_place(text: &str, place: &Path) -> String {
    let Ok(J::Obj(members)) = parse(text) else {
        return text.to_string();
    };
    let mut members: Vec<_> = members.iter().cloned().collect();
    members.push((
        "place".into(),
        J::Str(absolute(place).display().to_string().into()),
    ));
    emit(&J::Obj(members.into()))
}

/// `path` as an absolute path, not resolved through links: the place a front end is told must not depend on its working folder.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The folder of the name entries of a work folder.
const NAMES: &str = "names";

/// The file of the name entry of `unit` in the work folder `root`: named by the SHA-256 of the unit's name, since a disk may
/// not tell two names that differ in case apart.
fn entry_path(root: &Path, unit: &str) -> PathBuf {
    root.join(NAMES).join(codec::sha256::hex(unit.as_bytes()))
}

/// The key the name entry of `unit` states, or none when there is no entry.
///
/// # Errors
/// An `io` refusal when the entry is not one this library wrote (a link, a folder, other text): nothing was read or written.
fn entry_of(root: &Path, unit: &str) -> Result<Option<String>, Refusal> {
    let path = entry_path(root, unit);
    match std::fs::symlink_metadata(&path) {
        Ok(held) if held.file_type().is_file() => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Ok(_) | Err(_) => return Err(foreign_entry(&path)),
    }
    let text = std::fs::read_to_string(&path).map_err(|_| foreign_entry(&path))?;
    entry_read(&text)
        .filter(|(stated, _)| stated == unit)
        .map(|(_, key)| Some(key))
        .ok_or_else(|| foreign_entry(&path))
}

/// `(unit, key)` a name entry's text states, or none when it is not exactly that.
fn entry_read(text: &str) -> Option<(String, String)> {
    let value = parse(text).ok()?;
    let J::Obj(members) = &value else {
        return None;
    };
    let (unit, key) = (value.get("unit")?.str()?, value.get("key")?.str()?);
    (members.len() == 2 && plain(key)).then(|| (unit.to_string(), key.to_string()))
}

/// The refusal of the name entry at `path`.
fn foreign_entry(path: &Path) -> Refusal {
    io(format!(
        "{}: is not a name entry this library wrote; nothing was read or written",
        path.display()
    ))
}

/// Points the name entry of `unit` in the work folder `root` at the build of `key`: written to a private sibling, then
/// renamed over the entry.
fn point(root: &Path, unit: &str, key: &str) -> Result<(), Refusal> {
    let path = entry_path(root, unit);
    let dir = root.join(NAMES);
    if std::fs::symlink_metadata(&dir).is_ok_and(|held| !held.file_type().is_dir()) {
        return Err(foreign_entry(&dir));
    }
    std::fs::create_dir_all(&dir).map_err(|e| Refusal::io(&dir.display().to_string(), &e))?;
    let private = sibling(&path, "part");
    let text = emit(&J::Obj(
        vec![
            ("unit".into(), J::Str(unit.to_string().into())),
            ("key".into(), J::Str(key.to_string().into())),
        ]
        .into(),
    ));
    std::fs::write(&private, text).map_err(|e| Refusal::io(&private.display().to_string(), &e))?;
    std::fs::rename(&private, &path).map_err(|e| {
        let _ = std::fs::remove_file(&private);
        Refusal::io(&path.display().to_string(), &e)
    })
}

/// Writes `draft` into `folder` whole, or answers the whole build already there.
fn place(draft: Draft, folder: &Path, store: Option<&Layout>) -> Result<String, Refusal> {
    if let Some(answer) = present(folder)? {
        clear_left(folder, store);
        return Ok(answer);
    }
    let parent = folder.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| Refusal::io(&parent.display().to_string(), &e))?;
    let private = sibling(folder, "part");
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
            Some(answer) => Ok(answer),
            None => Err(why),
        };
    }
    clear_left(folder, store);
    read_place(folder)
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

/// The record of the whole build the place `folder` holds, after checking every file against its digest.
///
/// # Errors
/// An `io` refusal: `<folder>: holds no published.json`, `<folder>: published.json is not a build record (<reason>); build again`, `<folder>:
/// <file> does not match its digest; build again`.
fn read_place(folder: &Path) -> Result<String, Refusal> {
    let at = folder.display();
    let text = match std::fs::read_to_string(folder.join(RECORD)) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(io(format!("{at}: holds no {RECORD}")))
        }
        Err(e) => return Err(Refusal::io(&format!("{at}: {RECORD}"), &e)),
    };
    let record = BuildRecord::from_json(&text).map_err(|why| {
        io(format!(
            "{at}: {RECORD} is not a build record ({}); build again",
            why.message
        ))
    })?;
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

/// The place `folder` holds as the answer of a read: its record with `"place"`.
fn read_answer(folder: &Path) -> Result<String, Refusal> {
    read_place(folder).map(|text| with_place(&text, folder))
}

/// The build `ask` names in `folder`, as its record with `"place"`, after checking every file against its digest. A folder that
/// holds a `published.json` is one build's place and answers that build. Else a key reads `<folder>/builds/<key>` (an absent key
/// answers `{"place": null}`), a unit name reads the build its name entry states, and no ask reads the folder's one build.
///
/// # Errors
/// An `io` refusal: the sentences of [`read_place`]; `<folder>: holds no build of '<unit>' (built: <names>)`; `<folder>: holds
/// <n> builds (<unit names>); name the kernel to load or read a build's place`; a name entry this library did not write.
pub fn published(folder: &Path, ask: &Ask) -> Result<String, Refusal> {
    let at = folder.display();
    if folder.join(RECORD).is_file() {
        let text = read_place(folder)?;
        let record = BuildRecord::from_json(&text)?;
        let held = match ask {
            Ask::Any => true,
            Ask::Key(key) => record.key == *key,
            Ask::Unit(unit) => record.units.iter().any(|u| u.name == *unit),
        };
        if !held {
            return Err(match ask {
                Ask::Key(key) => io(format!("{at}: holds the build {}, not {key}", record.key)),
                Ask::Unit(unit) => io(format!(
                    "{at}: holds no build of {} (built: {})",
                    quote(unit),
                    names_text(&unit_names(&[record]))
                )),
                Ask::Any => unreachable!("no ask holds every build"),
            });
        }
        return Ok(with_place(&text, folder));
    }
    match ask {
        Ask::Key(key) => {
            let place = Layout::new(folder).build(key);
            if !place.join(RECORD).is_file() {
                return Ok(emit(&J::Obj(vec![("place".into(), J::Null)].into())));
            }
            read_answer(&place)
        }
        Ask::Unit(unit) => {
            let held = entry_of(folder, unit)?
                .map(|key| Layout::new(folder).build(&key))
                .filter(|place| place.join(RECORD).is_file());
            match held {
                Some(place) => read_answer(&place),
                None => Err(io(format!(
                    "{at}: holds no build of {} (built: {})",
                    quote(unit),
                    names_text(&unit_names(&all_builds(folder)?.1))
                ))),
            }
        }
        Ask::Any => {
            let (places, records) = all_builds(folder)?;
            match places.as_slice() {
                [] => Err(io(format!("{at}: holds no {RECORD}"))),
                [one] => read_answer(one),
                many => Err(io(format!(
                    "{at}: holds {} builds ({}); name the kernel to load or read a build's place",
                    many.len(),
                    names_text(&unit_names(&records))
                ))),
            }
        }
    }
}

/// The places under `folder/builds` that hold a record, sorted, and the records read from them (a record that cannot be read
/// is not listed).
fn all_builds(folder: &Path) -> Result<(Vec<PathBuf>, Vec<BuildRecord>), Refusal> {
    let builds = folder.join("builds");
    let mut places: Vec<PathBuf> = match std::fs::read_dir(&builds) {
        Ok(entries) => entries
            .flatten()
            // a private sibling of a killed publish (`.<key>.<pid>.<n>.part`, `.damaged`) is no build
            .filter(|e| plain(&e.file_name().to_string_lossy()))
            .map(|e| e.path())
            .filter(|p| p.join(RECORD).is_file())
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
        Err(e) => return Err(Refusal::io(&builds.display().to_string(), &e)),
    };
    places.sort();
    let records = places
        .iter()
        .filter_map(|p| std::fs::read_to_string(p.join(RECORD)).ok())
        .filter_map(|t| BuildRecord::from_json(&t).ok())
        .collect();
    Ok((places, records))
}

/// The unit names of `records`, sorted and without repeats.
fn unit_names(records: &[BuildRecord]) -> Vec<String> {
    let mut names: Vec<String> = records
        .iter()
        .flat_map(|r| r.units.iter().map(|u| u.name.clone()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// `names` as a sentence lists them; `none` for no name.
fn names_text(names: &[String]) -> String {
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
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
        .map_or_else(Default::default, |n| n.to_string_lossy().into_owned());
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
    if let Ok(answer) = read_place(folder) {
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

/// Whether `name` names a file inside a folder and nothing else, on every platform the store runs on: not empty, no separator
/// of either kind, no drive or stream mark, not hidden (so neither `.` nor `..`), no NUL. The publish and the read of a build
/// both decide by this one rule.
fn plain(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', ':', '\0'])
}

/// Refuses a file name `name` of the member `member` of the build record that is not [`plain`], naming it: a reader opens
/// every file of a record by joining its name to the build's folder, so a name that is not plain would reach outside it.
fn require_plain(member: &str, name: &str) -> Result<(), Refusal> {
    if plain(name) {
        return Ok(());
    }
    Err(Refusal::bad_request(format!(
        "the build record's {member} names {}, which is not a plain file name",
        quote(name)
    )))
}

impl Draft {
    /// The draft of the publish `inputs` states; nothing is read from disk.
    fn of(inputs: &str) -> Result<(Draft, Role), Refusal> {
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
        let role = Role::of(&text_at(&value, "where")?)?;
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
            .map_or_else(Default::default, |e| format!(".{}", e.to_string_lossy()));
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
            let (unit, image) = built_unit(&mut units, call, build)?;
            let link = format!("{unit}{suffix}");
            let source = build
                .get("source")
                .and_then(J::str)
                .ok_or_else(|| bad("build's source"))?;
            let path = built_file(build, source).ok_or_else(|| bad("build's source file"))?;
            if !plain(source) {
                return Err(Refusal::bad_request(format!(
                    "the source name {} is not a plain file name",
                    quote(source)
                )));
            }
            if link != library {
                add(&mut files, link, Origin::Library)?;
            }
            add(&mut files, source.to_string(), Origin::Copy(path))?;
            if let Some(image) = image {
                let path = built_file(build, &image).ok_or_else(|| bad("build's image file"))?;
                add(&mut files, image, Origin::Copy(path))?;
            }
        }
        for unit in &mut units {
            unit.digest = codec::sha256::hex(unit.description.to_json().as_bytes());
        }
        let key = text_at(&value, "key")?;
        if !plain(&key) {
            return Err(Refusal::bad_request(format!(
                "the build key {} is not a plain file name",
                quote(&key)
            )));
        }
        Ok((
            Draft {
                record: BuildRecord {
                    key,
                    library,
                    loads,
                    units,
                    files: vec![],
                },
                files,
            },
            role,
        ))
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
            if !plain(name) {
                return Err(Refusal::bad_request(format!(
                    "the unit name {} is not a plain file name",
                    quote(name)
                )));
            }
            let description = Description::from_value(
                u.get("description")
                    .ok_or_else(|| bad("answer's unit description"))?,
            )?;
            Ok(UnitRecord {
                name: name.to_string(),
                digest: String::new(),
                description,
                image: None,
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

/// The path the build answer `build` states for its file `name`.
fn built_file(build: &J, name: &str) -> Option<PathBuf> {
    build
        .get("files")
        .and_then(|f| f.get(name))
        .and_then(J::str)
        .map(PathBuf::from)
}

/// Adds what the build answer `build` of the build call `call` made to the description of its unit, and names the unit and, when
/// the built target states an `image` fact (the target makes an image of the unit), the file of the build's artifact, which
/// becomes the unit's image.
fn built_unit(
    units: &mut [UnitRecord],
    call: &J,
    build: &J,
) -> Result<(String, Option<String>), Refusal> {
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
    let makes_image = entry.facts.get("image").is_some();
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
        seconds: member("seconds"),
        complaint: build
            .get("report")
            .and_then(|r| r.get("complaint"))
            .cloned()
            .unwrap_or(J::Null),
    });
    if !makes_image {
        return Ok((name.to_string(), None));
    }
    let image = build
        .get("artifact")
        .and_then(J::str)
        .filter(|file| plain(file))
        .ok_or_else(|| bad("build's artifact (a plain file name)"))?;
    if unit.image.as_deref().is_some_and(|had| had != image) {
        return Err(Refusal::bad_request(format!(
            "the unit {} has two images, {} and {}",
            quote(name),
            quote(unit.image.as_deref().unwrap_or_default()),
            quote(image)
        )));
    }
    unit.image = Some(image.to_string());
    Ok((name.to_string(), Some(image.to_string())))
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

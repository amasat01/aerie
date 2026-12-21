//! Reading and checking the manifest `aerie.json` of one AERIE folder.
use crate::target::{canonical, not_an_id, shown};
use aerie_record::json::name;
use codec::json::{parse, J};
use std::path::Path;

/// The file a folder holds its manifest in.
pub const FILE: &str = "aerie.json";
/// The members a manifest states, in the order the checked manifest keeps them.
const MEMBERS: [&str; 3] = ["name", "version", "targets"];
/// The members every row of `targets` states.
const ROW_MEMBERS: [&str; 5] = ["request", "about", "cut", "entry", "format"];
/// The members a row may state: `retired`, the request words the target was once asked by, which a request may no longer use.
const OPTIONAL_ROW_MEMBERS: [&str; 2] = ["retired", "class"];
/// Whether `word` can be a row's `class`: one lowercase word naming the kind of machine the target runs on, which a user may type
/// where a target is named. The rows state the words, the base holds none. A target of no class (freestanding C source) states none.
fn is_class_word(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase())
}
/// The words a row's `cut` states: whether the target leads the lowering of a build or follows the target that does.
const CUTS: [&str; 2] = ["leads", "follows"];
/// The words a row's `entry` states: how the target's build is entered.
const ENTRIES: [&str; 3] = ["host", "device", "source"];

/// The members of `wanted` that the object `object` does not state, in the order of `wanted`.
fn lacking<'a>(object: &J, wanted: &[&'a str]) -> Vec<&'a str> {
    wanted
        .iter()
        .copied()
        .filter(|m| object.get(m).is_none())
        .collect()
}

/// The checked row for `row` of the manifest at `path`: every member present and the request in its canonical spelling, the
/// word a user reads and types.
fn checked_row(path: &str, row: &J) -> Result<J, String> {
    let J::Obj(members) = row else {
        return Err(format!("{path}: a target row is not an object"));
    };
    let missing = lacking(row, &ROW_MEMBERS);
    if !missing.is_empty() {
        let request = row.get("request").map_or_else(|| "None".to_string(), name);
        return Err(format!(
            "{path}: target {request} lacks {}",
            missing.join(", ")
        ));
    }
    if let Some((unknown, _)) = members
        .iter()
        .find(|(k, _)| !ROW_MEMBERS.contains(&&**k) && !OPTIONAL_ROW_MEMBERS.contains(&&**k))
    {
        return Err(format!(
            "{path}: a target row states {} (the members are {}, and optionally {}); a misspelt member is refused, never \
             ignored",
            aerie_record::json::quote(unknown),
            aerie_record::json::python_list(&ROW_MEMBERS),
            aerie_record::json::python_list(&OPTIONAL_ROW_MEMBERS)
        ));
    }
    for (member, words) in [("cut", &CUTS[..]), ("entry", &ENTRIES[..])] {
        let word = row.get(member).and_then(J::str);
        if !word.is_some_and(|w| words.contains(&w)) {
            return Err(format!(
                "{path}: the target row member {member} is {}; it is one of {}",
                row.get(member).map_or_else(|| "None".to_string(), name),
                aerie_record::json::python_list(words)
            ));
        }
    }
    if let Some(class) = row.get("class") {
        if !class.str().is_some_and(is_class_word) {
            return Err(format!(
                "{path}: the target row member class is {}; it is one lowercase word",
                name(class)
            ));
        }
    }
    let request = match row.get("request") {
        Some(J::Str(text)) => canonical(text),
        other => Err(not_an_id(&other.map_or_else(|| "None".to_string(), name))),
    }
    .map_err(|why| format!("{path}: the target request: {why}"))?;
    retired_refusal(path, row)?;
    let pairs: Vec<_> = members
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                if k == "request" {
                    J::Str(request.clone().into())
                } else {
                    v.clone()
                },
            )
        })
        .collect();
    Ok(J::Obj(pairs.into()))
}

/// Refuses a row whose `retired` member is not a list of request words, each a target id.
fn retired_refusal(path: &str, row: &J) -> Result<(), String> {
    let Some(retired) = row.get("retired") else {
        return Ok(());
    };
    let J::Arr(words) = retired else {
        return Err(format!(
            "{path}: the target row member retired is not a list of request words"
        ));
    };
    for word in words.iter() {
        match word {
            J::Str(text) => canonical(text).map(|_| ()),
            other => Err(not_an_id(&name(other))),
        }
        .map_err(|why| format!("{path}: the retired request words: {why}"))?;
    }
    Ok(())
}

/// The refusal for a manifest whose members or keys are not those of an AERIE, or `None` when its shape is right.
fn shape_refusal(path: &str, manifest: &J) -> Option<String> {
    let J::Obj(pairs) = manifest else {
        return Some(format!("{path}: the manifest is not a JSON object"));
    };
    let missing = lacking(manifest, &MEMBERS);
    if !missing.is_empty() {
        return Some(format!("{path}: the manifest lacks {}", missing.join(", ")));
    }
    if manifest.get("wings").is_some() {
        return Some(format!(
            "{path}: a backend keeps its wings inside its library; a Python wing is refused"
        ));
    }
    let mut unknown: Vec<&str> = pairs
        .iter()
        .map(|(k, _)| &**k)
        .filter(|k| !MEMBERS.contains(k))
        .collect();
    unknown.sort_unstable();
    unknown.first().map(|key| {
        format!(
            "{path}: unknown manifest key {} (the keys are {}); a misspelt key is refused, never ignored",
            aerie_record::json::quote(key),
            aerie_record::json::python_list(&MEMBERS)
        )
    })
}

/// The manifest of `folder`, checked, as the object `{"folder", "name", "version", "targets", "shown"}` whose target requests are in
/// their canonical spelling and whose `shown` is the name as a user reads it ([`shown`]). The door number and the runtime door are the library's to state, so a manifest that states either is refused
/// as one that states an unknown member.
///
/// # Errors
/// The sentence that names the manifest file and the rule broken: the file is not readable JSON, a member is missing or
/// unknown, a Python wing is stated, a row lacks a member, a target id is outside the grammar, or one id is stated in more
/// than one row.
pub fn read(folder: &Path) -> Result<J, String> {
    let file = folder.join(FILE);
    let path = file.display().to_string();
    let text = std::fs::read_to_string(&file)
        .map_err(|why| format!("{path}: no readable {FILE} ({why})"))?;
    let manifest = parse(&text).map_err(|why| format!("{path}: no readable {FILE} ({why})"))?;
    if let Some(refusal) = shape_refusal(&path, &manifest) {
        return Err(refusal);
    }
    let J::Arr(rows) = manifest.get("targets").cloned().unwrap_or(J::Null) else {
        return Err(format!("{path}: the manifest member targets is not a list"));
    };
    let rows = rows
        .iter()
        .map(|row| checked_row(&path, row))
        .collect::<Result<Vec<_>, _>>()?;
    let ids: Vec<&str> = rows
        .iter()
        .filter_map(|r| r.get("request")?.str())
        .collect();
    let mut twice: Vec<&&str> = ids
        .iter()
        .filter(|id| ids.iter().filter(|o| o == id).count() > 1)
        .collect();
    twice.sort_unstable();
    if let Some(twice) = twice.first() {
        return Err(format!(
            "{path}: the manifest states the target id {} in more than one row (ids are compared in their one spelling)",
            aerie_record::json::quote(twice)
        ));
    }
    let mut checked = vec![("folder".into(), J::Str(folder.display().to_string().into()))];
    for member in MEMBERS {
        let value = if member == "targets" {
            J::Arr(rows.clone().into())
        } else {
            manifest.get(member).cloned().unwrap_or(J::Null)
        };
        checked.push((member.into(), value));
    }
    // the machine name stems the library's file, its entry point and its folder; `shown` is the form a user reads
    let name = manifest.get("name").and_then(J::str).unwrap_or_default();
    checked.push(("shown".into(), J::Str(shown(name).into())));
    Ok(J::Obj(checked.into()))
}

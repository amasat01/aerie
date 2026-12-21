//! The AERIEs a search found, and which of them serves a target.
use crate::manifest;
use crate::target::canonical;
use aerie_record::json::{emit, quote};
use aerie_record::plan::unserved;
use codec::json::{parse, J};
use std::borrow::Cow;
use std::path::Path;

/// The roster of `folders` (a JSON list of paths) as the object `{"aeries": [<checked manifest>, ...], "refused": {<folder>:
/// <why>}, "searched": [<folder>, ...], "host": <AERIE> | null, "host_backend": <the host's `shown`> | null}`. A folder whose manifest is refused is isolated: the others are kept and its reason is stated. A folder whose
/// AERIE has the name of an earlier one is skipped. `host` names the AERIE with a row whose build is entered on the host
/// (`entry: "host"`), which a door reading host memory loads; none when no row is.
///
/// # Errors
/// The sentence naming both AERIEs when two enter host memory, the one naming the target id and both AERIEs when two AERIEs serve one canonical id, or the one saying `folders` is
/// not a JSON list of paths.
pub fn of_folders(folders: &str) -> Result<String, String> {
    let J::Arr(list) = parse(folders)? else {
        return Err("the folders are not a JSON list of paths".into());
    };
    let (mut found, mut refused): (Vec<J>, Vec<(Cow<str>, J)>) = (vec![], vec![]);
    for folder in list.iter() {
        let J::Str(folder) = folder else {
            return Err("the folders are not a JSON list of paths".into());
        };
        match manifest::read(Path::new(&**folder)) {
            Ok(one) => {
                if found.iter().all(|seen| {
                    seen.get("name").and_then(J::str) != one.get("name").and_then(J::str)
                }) {
                    found.push(one);
                }
            }
            Err(why) => refused.push((folder.clone(), J::Str(why.into()))),
        }
    }
    owners(&found)?;
    let hosts: Vec<&J> = found
        .iter()
        .filter(|aerie| {
            let rows = aerie.get("targets").map_or(&[][..], J::arr);
            rows.iter()
                .any(|row| row.get("entry").and_then(J::str) == Some("host"))
        })
        .collect();
    if let [first, second, ..] = hosts[..] {
        let name = |aerie: &J| {
            aerie
                .get("name")
                .and_then(J::str)
                .unwrap_or_default()
                .to_string()
        };
        return Err(format!(
            "two libraries enter host memory: {} and {}; remove one from the search path",
            name(first),
            name(second)
        ));
    }
    let host_of = |member: &str| {
        hosts
            .first()
            .and_then(|aerie| aerie.get(member).cloned())
            .unwrap_or(J::Null)
    };
    let (host, host_backend) = (host_of("name"), host_of("shown"));
    Ok(emit(&J::Obj(
        vec![
            ("aeries".into(), J::Arr(found.into())),
            ("refused".into(), J::Obj(refused.into())),
            ("searched".into(), J::Arr(list)),
            ("host".into(), host),
            ("host_backend".into(), host_backend),
        ]
        .into(),
    )))
}

/// `(target id, AERIE name)` of every target of `aeries`, in order.
///
/// # Errors
/// The sentence naming the id and both AERIEs when two of them state one id.
fn owners(aeries: &[J]) -> Result<Vec<(String, String)>, String> {
    let mut owned: Vec<(String, String)> = vec![];
    for aerie in aeries {
        let who = aerie.get("name").and_then(J::str).unwrap_or_default();
        for row in aerie.get("targets").map_or(&[][..], J::arr) {
            let id = row.get("request").and_then(J::str).unwrap_or_default();
            if let Some((_, first)) = owned.iter().find(|(known, _)| known == id) {
                return Err(format!(
                    "target {} is served by both {} and {}; keep one",
                    quote(id),
                    quote(first),
                    quote(who)
                ));
            }
            owned.push((id.to_string(), who.to_string()));
        }
    }
    for aerie in aeries {
        for (word, _) in retired_words(aerie) {
            let retired = canonical(word)?;
            if let Some((_, server)) = owned.iter().find(|(known, _)| *known == retired) {
                return Err(format!(
                    "target {} is retired by {} and served by {}; keep one",
                    quote(&retired),
                    quote(aerie.get("name").and_then(J::str).unwrap_or_default()),
                    quote(server)
                ));
            }
        }
    }
    Ok(owned)
}

/// `(retired request word, its row)` of every row of `aerie` that states retired words, in order.
fn retired_words(aerie: &J) -> Vec<(&str, &J)> {
    aerie
        .get("targets")
        .map_or(&[][..], J::arr)
        .iter()
        .flat_map(|row| {
            row.get("retired")
                .map_or(&[][..], J::arr)
                .iter()
                .filter_map(J::str)
                .map(move |word| (word, row))
        })
        .collect()
}

/// The refusal of `id` when a row of `aeries` states it among its retired words: the retired word, the request that replaced
/// it and how a build writes the new word.
fn retired_refusal(aeries: &[J], id: &str) -> Option<String> {
    aeries.iter().flat_map(retired_words).find_map(|(word, row)| {
        let now = row.get("request").and_then(J::str)?;
        (canonical(word).ok()? == id).then(|| {
            format!(
                r#"the target "{word}" is spelled "{now}": write targets=("{now}",) and options "{now}.<key>""#
            )
        })
    })
}

/// How the row that states the request `id` is entered (`host`, `device` or `source`); empty for an id no row states.
fn entry_of<'a>(aeries: &'a [J], id: &str) -> &'a str {
    aeries
        .iter()
        .flat_map(|aerie| aerie.get("targets").map_or(&[][..], J::arr))
        .find(|row| row.get("request").and_then(J::str) == Some(id))
        .and_then(|row| row.get("entry").and_then(J::str))
        .unwrap_or_default()
}

/// The class the row of `id` states, none for a row of no class.
fn class_of<'a>(aeries: &'a [J], id: &str) -> Option<&'a str> {
    aeries
        .iter()
        .flat_map(|aerie| aerie.get("targets").map_or(&[][..], J::arr))
        .find(|row| row.get("request").and_then(J::str) == Some(id))
        .and_then(|row| row.get("class").and_then(J::str))
}

/// The exact id a class word names: the one target whose row states that class. Another word is returned as it is, and so is a word
/// that is the id of a target served (an exact id wins).
///
/// # Errors
/// The sentence naming the class and both targets when two states it.
fn resolved(aeries: &[J], owned: &[(String, String)], word: &str) -> Result<String, String> {
    if owned.iter().any(|(known, _)| known == word) {
        return Ok(word.to_string());
    }
    let named: Vec<&str> = owned
        .iter()
        .map(|(id, _)| id.as_str())
        .filter(|id| class_of(aeries, id) == Some(word))
        .collect();
    match named[..] {
        [] => Ok(word.to_string()),
        [only] => Ok(only.to_string()),
        _ => Err(format!(
            "the class {word} is served by more than one target, {}; name the one",
            named
                .iter()
                .map(|id| quote(id))
                .collect::<Vec<_>>()
                .join(" and ")
        )),
    }
}

/// The device targets served, comma separated; `none is served` for no device.
fn devices_served(aeries: &[J], owned: &[(String, String)]) -> String {
    let devices: Vec<&str> = owned
        .iter()
        .filter(|(id, _)| entry_of(aeries, id) == "device")
        .map(|(id, _)| id.as_str())
        .collect();
    if devices.is_empty() {
        return "none is served".to_string();
    }
    devices.join(", ")
}

/// The answer for a place `<id>:<ordinal>`: the id, its AERIE and the ordinal, when the id is a device row served and the ordinal
/// is decimal digits of a whole number.
fn placed(aeries: &[J], owned: &[(String, String)], place: &str) -> Result<String, String> {
    let refused = || {
        format!(
            "the place {} is not '<target>:<ordinal>' of a device target ({})",
            quote(place),
            devices_served(aeries, owned)
        )
    };
    let (id, ordinal) = place.trim().split_once(':').ok_or_else(refused)?;
    let digits = !ordinal.is_empty() && ordinal.bytes().all(|b| b.is_ascii_digit());
    let ordinal = ordinal
        .parse::<u32>()
        .ok()
        .filter(|_| digits)
        .ok_or_else(refused)?;
    let id = canonical(id).map_err(|_| refused())?;
    let id = resolved(aeries, owned, &id)?;
    let (id, aerie) = owned
        .iter()
        .find(|(known, _)| *known == id && entry_of(aeries, known) == "device")
        .ok_or_else(refused)?;
    Ok(emit(&J::Obj(
        vec![
            ("id".into(), J::Str(id.clone().into())),
            ("aerie".into(), J::Str(aerie.clone().into())),
            ("backend".into(), J::Str(shown_of(aeries, aerie).into())),
            ("ordinal".into(), J::Num(f64::from(ordinal))),
        ]
        .into(),
    )))
}

/// The word a user reads for the AERIE named `name`, which its checked manifest states as `shown`.
fn shown_of(aeries: &[J], name: &str) -> String {
    aeries
        .iter()
        .find(|aerie| aerie.get("name").and_then(J::str) == Some(name))
        .and_then(|aerie| aerie.get("shown").and_then(J::str))
        .unwrap_or(name)
        .to_string()
}

/// Which AERIE serves `target` (any spelling of the id), over `roster` as [`of_folders`] answered it: the object `{"id": the
/// canonical id, "aerie": the AERIE's name (a file stem), "backend": the same as a user reads it}`, with `"ordinal": 0` when the row is entered on a device. A place written
/// `<id>:<ordinal>` answers the same object with that ordinal.
///
/// # Errors
/// The sentence of [`canonical`] for a name that is no target id; for an id nobody serves, the sentence naming it, the ids
/// that are served, the folders searched and every folder refused with its reason; for a place, the sentence naming it and the
/// device targets served, when its id is no device target served or its ordinal is not decimal digits.
pub fn serving(roster: &str, target: &str) -> Result<String, String> {
    if target.contains(':') {
        let roster = parse(roster)?;
        let aeries = roster.get("aeries").map_or(&[][..], J::arr);
        return placed(aeries, &owners(aeries)?, target);
    }
    let id = canonical(target)?;
    let roster = parse(roster)?;
    let aeries = roster.get("aeries").map_or(&[][..], J::arr);
    let owned = owners(aeries)?;
    let id = resolved(aeries, &owned, &id)?;
    if let Some((id, aerie)) = owned.iter().find(|(known, _)| *known == id) {
        let mut members = vec![
            ("id".into(), J::Str(id.clone().into())),
            ("aerie".into(), J::Str(aerie.clone().into())),
            ("backend".into(), J::Str(shown_of(aeries, aerie).into())),
        ];
        if entry_of(aeries, id) == "device" {
            members.push(("ordinal".into(), J::Num(0.0)));
        }
        return Ok(emit(&J::Obj(members.into())));
    }
    if let Some(refusal) = retired_refusal(aeries, &id) {
        return Err(refusal);
    }
    Err(unserved(&roster, &id))
}

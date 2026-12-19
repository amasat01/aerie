//! The AERIEs a search found, and which of them serves a target.
use crate::manifest;
use crate::target::canonical;
use aerie_record::json::{emit, quote};
use codec::json::{parse, J};
use std::borrow::Cow;
use std::path::Path;

/// The roster of `folders` (a JSON list of paths) as the object `{"aeries": [<checked manifest>, ...], "refused": {<folder>:
/// <why>}, "searched": [<folder>, ...], "host": <AERIE> | null}`. A folder whose manifest is refused is isolated: the others are kept and its reason is stated. A folder whose
/// AERIE has the name of an earlier one is skipped. `host` names the AERIE of the first row whose build is entered on the host
/// (`entry: "host"`), in the order searched, which a door reading host memory loads; none when no row is.
///
/// # Errors
/// The sentence naming the target id and both AERIEs when two AERIEs serve one canonical id, or the one saying `folders` is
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
    let host = found
        .iter()
        .find(|aerie| {
            let rows = aerie.get("targets").map_or(&[][..], J::arr);
            rows.iter()
                .any(|row| row.get("entry").and_then(J::str) == Some("host"))
        })
        .and_then(|aerie| aerie.get("name").cloned())
        .unwrap_or(J::Null);
    Ok(emit(&J::Obj(
        vec![
            ("aeries".into(), J::Arr(found.into())),
            ("refused".into(), J::Obj(refused.into())),
            ("searched".into(), J::Arr(list)),
            ("host".into(), host),
        ]
        .into(),
    )))
}

/// `(target id, AERIE name, the id as its manifest writes it)` of every target of `aeries`, in order.
///
/// # Errors
/// The sentence naming the id and both AERIEs when two of them state one id.
fn owners(aeries: &[J]) -> Result<Vec<(String, String, String)>, String> {
    let mut owned: Vec<(String, String, String)> = vec![];
    for aerie in aeries {
        let who = aerie.get("name").and_then(J::str).unwrap_or_default();
        for row in aerie.get("targets").map_or(&[][..], J::arr) {
            let id = row.get("request").and_then(J::str).unwrap_or_default();
            let written = row.get("written").and_then(J::str).unwrap_or(id);
            if let Some((_, first, _)) = owned.iter().find(|(known, _, _)| known == id) {
                return Err(format!(
                    "target {} is served by both {} and {}; keep one",
                    quote(id),
                    quote(first),
                    quote(who)
                ));
            }
            owned.push((id.to_string(), who.to_string(), written.to_string()));
        }
    }
    for aerie in aeries {
        for (word, _) in retired_words(aerie) {
            let retired = canonical(word)?;
            if let Some((_, server, _)) = owned.iter().find(|(known, _, _)| *known == retired) {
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
/// it and how a build writes the new word, all in the manifest's own words.
fn retired_refusal(aeries: &[J], id: &str) -> Option<String> {
    aeries.iter().flat_map(retired_words).find_map(|(word, row)| {
        let now = row.get("written").and_then(J::str)?;
        (canonical(word).ok()? == id).then(|| {
            format!(
                r#"the target "{word}" is spelled "{now}": write targets=("{now}",) and options "{now}.<key>""#
            )
        })
    })
}

/// The served targets, as their manifests write them, as a tuple is spelled in a sentence; `none` for no target.
fn served(words: &[&str]) -> String {
    match words {
        [] => "none".into(),
        [one] => format!("({},)", quote(one)),
        many => format!(
            "({})",
            many.iter().map(|i| quote(i)).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Which AERIE serves `target` (any spelling of the id), over `roster` as [`of_folders`] answered it: the object `{"id": the
/// canonical id, "aerie": the AERIE's name}`.
///
/// # Errors
/// The sentence of [`canonical`] for a name that is no target id; for an id nobody serves, the sentence naming it, the ids
/// that are served, the folders searched and every folder refused with its reason.
pub fn serving(roster: &str, target: &str) -> Result<String, String> {
    let id = canonical(target)?;
    let roster = parse(roster)?;
    let aeries = roster.get("aeries").map_or(&[][..], J::arr);
    let owned = owners(aeries)?;
    if let Some((id, aerie, _)) = owned.iter().find(|(known, _, _)| *known == id) {
        return Ok(emit(&J::Obj(
            vec![
                ("id".into(), J::Str(id.clone().into())),
                ("aerie".into(), J::Str(aerie.clone().into())),
            ]
            .into(),
        )));
    }
    if let Some(refusal) = retired_refusal(aeries, &id) {
        return Err(refusal);
    }
    let words: Vec<&str> = owned
        .iter()
        .map(|(_, _, written)| written.as_str())
        .collect();
    let mut why = String::new();
    for (_, reason) in roster.get("refused").map_or(&[][..], J::obj) {
        why.push_str("; refused: ");
        why.push_str(reason.str().unwrap_or_default());
    }
    let searched: Vec<&str> = roster
        .get("searched")
        .map_or(&[][..], J::arr)
        .iter()
        .filter_map(J::str)
        .collect();
    let searched = if searched.is_empty() {
        "no folder".to_string()
    } else {
        searched.join(", ")
    };
    Err(format!(
        "target {} is served by no backend found; the served targets are {} (searched: {searched}){why}",
        quote(&id),
        served(&words)
    ))
}

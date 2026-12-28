//! The merge of the answers of the libraries of one build: each library lowered the kernel for its own target, and the merge
//! returns the one answer a single library serving every target would have given.
use super::request::{texts, BuildCall, KernelAnswer, SettingsLeft, UnitAnswer};
use super::unit_meta::{TargetRecord, UnitMeta, Wire};
use aerie_record::description::{Description, TargetEntry};
use aerie_record::plan::Plan;
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, Refusal};
use codec::json::J;
use raptor_wings::held::HeldFrame;

/// The one answer over the answers of a build's libraries. The input is `{"plan": <the plan>, "answers": [<answer>, ...]}`: the
/// plan as `record::plan` states it, and the answers as the libraries returned them, in any order. Each library states the record
/// of its own target of every unit (the members that differ between targets); every other member must be the same in all the
/// answers, else the libraries did not lower to one cut and the merge is refused by the unit it differs in. The answers are joined
/// in the order of their target ids, so the records and the texts of a unit are in that order and the merged answer is the same
/// whatever order the answers came in; the C source of the meta is written over the entries of each linked file, not here.
///
/// # Errors
/// A sentence naming the member that is absent, an answer for a target the plan has no step for, a step with no answer, or two
/// answers for one target.
pub fn merge(input: &str) -> Result<String, Refusal> {
    let parsed = Contract::parse(input)?;
    let member = |name: &str| {
        parsed
            .0
            .get(name)
            .ok_or_else(|| bad(format!("merge: the input has no member {name:?}")))
    };
    let plan = Plan::from_json(&member("plan")?.to_text())
        .map_err(|why| bad(format!("merge: {}", why.message)))?;
    let order: Vec<&str> = plan.steps.iter().map(|s| s.target.as_str()).collect();
    let mut found = member("answers")?
        .arr()
        .iter()
        .map(|answer| KernelAnswer::from_json(&answer.to_text()))
        .collect::<Result<Vec<_>, _>>()?;
    if found.is_empty() {
        return Err(bad("a merge of no answers"));
    }
    for answer in &found {
        let key = key_of(answer);
        if !order.contains(&key.as_str()) {
            return Err(bad(format!(
                "merge: an answer is for the target {key:?}, which the plan has no step for"
            )));
        }
    }
    found.sort_by_key(key_of);
    let twice = found.windows(2).find_map(|pair| match pair {
        [first, second] if key_of(first) == key_of(second) => Some(key_of(first)),
        _ => None,
    });
    if let Some(key) = twice {
        return Err(bad(format!(
            "merge: two answers are for the target {key:?}"
        )));
    }
    if let Some(missing) = order
        .iter()
        .find(|id| !found.iter().any(|answer| key_of(answer) == **id))
    {
        return Err(bad(format!(
            "merge: the plan has a step for the target {missing:?} and no answer is for it"
        )));
    }
    let machines: Vec<(String, Option<String>)> = found
        .iter()
        .map(|answer| (key_of(answer), answer.machine.clone()))
        .collect();
    settings_agree(&found)?;
    let shared: Vec<String> = found
        .iter()
        .flat_map(|answer| answer.units.iter().map(|unit| unit.meta.name.clone()))
        .filter(|name| {
            let lists = |answer: &&KernelAnswer| answer.units.iter().any(|u| u.meta.name == *name);
            found.iter().filter(lists).count() > 1
        })
        .collect();
    for answer in &mut found {
        surfaced(answer, &shared)?;
    }
    let mut merged = found.remove(0);
    let mut earlier = vec![key_of(&merged)];
    for next in found {
        let key = key_of(&next);
        merged = join(merged, next, &earlier)?;
        earlier.push(key);
    }
    // the merged answer always states the record: a build with no device states it with every member unstated
    let costs = merged
        .dispatch_costs
        .get_or_insert_with(Default::default)
        .put();
    for unit in &mut merged.units {
        unit.meta.targets.sort_by(|a, b| a.key.cmp(&b.key));
        unit.texts.sort_by(|a, b| a.key.cmp(&b.key));
        if let Some(description) = &unit.description {
            let stated = state_build(description, plan.loads_backend.as_deref(), &costs)?;
            unit.description = Some(stated);
        }
    }
    merged.machine = None;
    merged.builds = builds_of(&merged, &plan, &machines)?;
    Ok(merged.to_json())
}

/// Checks the build settings against every answer: a key that every library left (no card declares it) is refused, and so is a key
/// that changes what a caller binds when a library of the build does not declare it. A text key only some libraries declare is
/// taken by those and left by the others.
fn settings_agree(answers: &[KernelAnswer]) -> Result<(), Refusal> {
    let lefts: Vec<(String, &SettingsLeft)> = answers
        .iter()
        .filter_map(|answer| Some((key_of(answer), answer.settings_left.as_ref()?)))
        .collect();
    let mut keys: Vec<&String> = lefts
        .iter()
        .flat_map(|(_, left)| left.undeclared.iter().chain(&left.surface))
        .collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let leaving: Vec<&String> = lefts
            .iter()
            .filter(|(_, left)| left.undeclared.contains(key))
            .map(|(id, _)| id)
            .collect();
        if leaving.len() == lefts.len() {
            return Err(bad(format!(
                "build settings key {key:?} is declared by none of the targets {leaving:?}: each target's card names the setting keys it accepts"
            )));
        }
        if !leaving.is_empty() && lefts.iter().any(|(_, left)| left.surface.contains(key)) {
            return Err(bad(format!(
                "build settings key {key:?} changes what a caller binds and the targets {leaving:?} do not declare it: state it only in a build whose every target declares it"
            )));
        }
    }
    Ok(())
}

/// The names of the scratch planes a description states: the wide inputs the target's placement made, which are no plane of the caller.
fn scratch_of(value: &J) -> Vec<String> {
    match value.get("wide_inputs") {
        Some(J::Arr(names)) => names
            .iter()
            .filter_map(|name| name.str().map(str::to_string))
            .collect(),
        _ => vec![],
    }
}

/// `value` without the rows of the scratch planes `scratch`: their names in a list, the pairs that name one second (`arg_spec`), the
/// members that are named for one, and the records of one (`name`).
fn without_scratch(value: &J, scratch: &[String]) -> J {
    let named = |item: &J| match item {
        J::Str(name) => scratch.iter().any(|s| s == &**name),
        J::Arr(pair) => pair
            .get(1)
            .and_then(J::str)
            .is_some_and(|name| scratch.iter().any(|s| s == name)),
        J::Obj(_) => item
            .get("name")
            .and_then(J::str)
            .is_some_and(|name| scratch.iter().any(|s| s == name)),
        _ => false,
    };
    match value {
        J::Arr(items) => J::Arr(
            items
                .iter()
                .filter(|item| !named(item))
                .map(|item| without_scratch(item, scratch))
                .collect::<Vec<_>>()
                .into(),
        ),
        J::Obj(members) => J::Obj(
            members
                .iter()
                .filter(|(name, _)| !scratch.iter().any(|s| s == &**name))
                .map(|(name, member)| (name.clone(), without_scratch(member, scratch)))
                .collect::<Vec<_>>()
                .into(),
        ),
        other => other.clone(),
    }
}

/// Takes from the surface the cells only the stages of `own`'s text pass between themselves (`internal`): they are the text's, not
/// the caller's.
fn drop_cells_between_stages(surface: &mut [(String, J)], own: &J) {
    let between: Vec<&str> = own.get("cells").map_or_else(Default::default, |cells| {
        cells
            .obj()
            .iter()
            .filter(|(_, cell)| cell.get("internal").is_some())
            .map(|(name, _)| &**name)
            .collect()
    });
    for (name, member) in surface {
        if let (true, J::Obj(cells)) = (name == "cells", member) {
            cells
                .to_mut()
                .retain(|(cell, _)| !between.contains(&&**cell));
        }
    }
}

/// The members of the unit `own` that differ from the `surface` its caller binds: the plan of its targets. The unit's name and
/// digest are the entry's own, not the source unit's, and stand in the surface.
fn plan_of(surface: &mut [(String, J)], own: &J) -> Vec<(String, J)> {
    let mut plan = vec![];
    for (name, member) in own.obj().iter().filter(|(name, _)| name != "targets") {
        let held = surface.iter().position(|(held, _)| held == name);
        match held {
            Some(at) if name == "kernel" || name == "digest" => surface[at].1 = member.clone(),
            Some(at) if surface[at].1 == *member => {}
            _ => plan.push((name.to_string(), member.clone())),
        }
    }
    plan
}

/// States in the description of every unit what a caller binds at its top level and what its target makes of the unit as the
/// target's plan. The caller's planes are the unit's source unit's when a stage split made the unit the entry of its stages, else
/// the unit's own; the scratch planes the target's placement made and the launch's wide layout are no plane of the caller. The
/// members of the unit that differ from that surface (its stage list, its scratch, its cells) are the plan of its targets. `shared`
/// names the units more than one answer of the build lists.
fn surfaced(answer: &mut KernelAnswer, shared: &[String]) -> Result<(), Refusal> {
    let key = key_of(answer);
    let described: Vec<(String, String)> = answer
        .units
        .iter()
        .filter_map(|u| Some((u.meta.name.clone(), u.description.clone()?)))
        .collect();
    for unit in &mut answer.units {
        let Some(text) = unit.description.clone() else {
            continue;
        };
        let own = Description::from_json(&text).map_err(|why| {
            bad(format!(
                "merge: the description of {:?}: {}",
                unit.meta.name, why.message
            ))
        })?;
        let own_value = own.to_value();
        let source = own_value
            .get("source")
            .and_then(|s| s.get("name"))
            .and_then(J::str)
            .and_then(|name| described.iter().find(|(held, _)| held == name));
        let caller = match source {
            Some((name, text)) => Description::from_json(text)
                .map_err(|why| {
                    bad(format!(
                        "merge: the description of {name:?}: {}",
                        why.message
                    ))
                })?
                .to_value(),
            None => own_value.clone(),
        };
        let mut scratch = scratch_of(&own_value);
        scratch.extend(scratch_of(&caller));
        let mut surface: Vec<(String, J)> = caller
            .obj()
            .iter()
            .filter(|(name, _)| name != "targets")
            .map(|(name, member)| (name.to_string(), member.clone()))
            .collect();
        if !scratch.is_empty() {
            for (name, member) in &mut surface {
                *member = without_scratch(member, &scratch);
                if name == "launch" {
                    if let J::Obj(parts) = member {
                        parts.to_mut().retain(|(part, _)| part != "wide");
                    }
                }
            }
        }
        drop_cells_between_stages(&mut surface, &own_value);
        let plan = plan_of(&mut surface, &own_value);
        let mut stated = own;
        // a unit several targets list has the entry of every one of them, one with no text for it included (its entry states no
        // `entry`), for each target's members of it are stated there; a unit one target lists is described as that target built alone
        let missing = !key.is_empty()
            && shared.contains(&unit.meta.name)
            && !stated.targets.iter().any(|(id, _)| *id == key);
        if missing {
            stated.targets.push((key.clone(), textless_entry()));
            stated.targets.sort_by(|a, b| a.0.cmp(&b.0));
        }
        if plan.is_empty() && source.is_none() && scratch.is_empty() && !missing {
            continue;
        }
        for (_, entry) in &mut stated.targets {
            if !plan.is_empty() {
                entry.plan = J::Obj(
                    plan.iter()
                        .map(|(n, m)| (n.clone().into(), m.clone()))
                        .collect::<Vec<_>>()
                        .into(),
                );
            }
        }
        let targets = stated.to_value().get("targets").cloned().unwrap_or(J::Null);
        surface.push(("targets".into(), targets));
        let value = J::Obj(
            surface
                .into_iter()
                .map(|(n, m)| (n.into(), m))
                .collect::<Vec<_>>()
                .into(),
        );
        let shown = Description::from_value(&value).map_err(|why| {
            bad(format!(
                "merge: the surface of {:?}: {}",
                unit.meta.name, why.message
            ))
        })?;
        unit.description = Some(shown.to_json());
    }
    Ok(())
}

/// The entry of a target in the description of a unit that target writes no text for: it states no `entry`, no box, no facts.
fn textless_entry() -> TargetEntry {
    TargetEntry {
        entry: None,
        thread_box: J::Null,
        steps_reverse: J::Null,
        facts: J::Obj(Vec::new().into()),
        block: J::Null,
        team: J::Null,
        plan: J::Null,
        built: None,
    }
}

/// The builds of the merged answer: for each unit with texts, one per step of the plan, in the plan's order. The ask of a build
/// is the unit's text for the step's target with the unit's meta, the step's machine, the defines the request states, then the
/// unit's own for that target, and the address width when the unit's is 8 bytes.
fn builds_of(
    merged: &KernelAnswer,
    plan: &Plan,
    machines: &[(String, Option<String>)],
) -> Result<Vec<BuildCall>, Refusal> {
    let mut calls = vec![];
    for unit in merged.units.iter().filter(|u| !u.texts.is_empty()) {
        for step in &plan.steps {
            let machine = machines
                .iter()
                .find(|(id, _)| *id == step.target)
                .and_then(|(_, machine)| machine.as_ref())
                .ok_or_else(|| {
                    bad(format!(
                        "merge: the answer for the target {:?} states no machine",
                        step.target
                    ))
                })?;
            // a unit the library of one target adds to the cut (a stage of its own split) is built for that target only
            let Some(text) = unit.texts.iter().find(|text| text.key == step.target) else {
                continue;
            };
            let mut defines = merged.build.defines.clone();
            defines.extend(
                unit.defines
                    .iter()
                    .filter(|(id, _)| *id == step.target)
                    .map(|(_, define)| define.clone()),
            );
            if unit.meta.address_bytes == 8 {
                defines.push("RAPTOR_ADDRESS_BITS=64".to_string());
            }
            // THE BUILD ASK, the one shape the build entry of every backend and the publish entry read, handed on unread by the
            // caller: `name` (the unit), `key` (the step's target id), `text`, `meta`, `machine` (the TEXT of the step's machine
            // answer, as its library answered it), `defines`, `opt_level`.
            let ask = Json::Obj(vec![
                ("name".into(), Json::Str(unit.meta.name.clone())),
                ("key".into(), Json::Str(text.key.clone())),
                ("text".into(), Json::Str(text.text.clone())),
                ("meta".into(), unit.meta.for_target(&step.target).put()),
                ("machine".into(), Json::Str(machine.clone())),
                ("defines".into(), texts(&defines)),
                (
                    "opt_level".into(),
                    Json::Str(merged.build.opt_level.clone()),
                ),
            ]);
            calls.push(BuildCall {
                aerie: step.aerie.clone(),
                backend: step.backend.clone(),
                unit: unit.meta.name.clone(),
                ask,
            });
        }
    }
    Ok(calls)
}

/// The id of the target an answer serves: the key of its first text (a unit without a text is a source unit and has none, and
/// then its first record's key names the target). An answer that names no target has the empty id.
fn key_of(answer: &KernelAnswer) -> String {
    answer
        .units
        .iter()
        .flat_map(|unit| {
            let texts = unit.texts.iter().map(|text| text.key.as_str());
            texts.chain(unit.meta.targets.iter().map(|record| record.key.as_str()))
        })
        .next()
        .unwrap_or_default()
        .to_string()
}

/// The member two answers state: the one that is stated, or the value they share.
fn either<T: PartialEq>(
    first: Option<T>,
    second: Option<T>,
    what: &str,
) -> Result<Option<T>, Refusal> {
    match (first, second) {
        (Some(a), Some(b)) if a != b => {
            Err(bad(format!("merge: the answers state different {what}")))
        }
        (a, b) => Ok(a.or(b)),
    }
}

/// Joins the answer of an earlier target with the answer of a later one; `earlier` are the ids of the targets of the earlier answers.
fn join(
    first: KernelAnswer,
    second: KernelAnswer,
    earlier: &[String],
) -> Result<KernelAnswer, Refusal> {
    if first.build != second.build {
        return Err(bad("merge: the answers carry different build settings"));
    }
    if first.working_set_bytes != second.working_set_bytes {
        return Err(bad(
            "merge: the answers differ in the library record or the working set",
        ));
    }
    let key = key_of(&second);
    let units = join_units(first.units, second.units, &key, earlier)?;
    Ok(KernelAnswer {
        units,
        meta_source: String::new(),
        working_set_bytes: first.working_set_bytes,
        wide_class: either(first.wide_class, second.wide_class, "wide classes")?,
        steps_reverse: super::unit_meta::StepsPair {
            host: either(
                first.steps_reverse.host,
                second.steps_reverse.host,
                "host steps tables",
            )?,
            device: either(
                first.steps_reverse.device,
                second.steps_reverse.device,
                "device steps tables",
            )?,
        },
        dispatch_costs: either(
            first.dispatch_costs,
            second.dispatch_costs,
            "dispatch costs",
        )?,
        settings_left: None,
        build: first.build,
        machine: None,
        builds: vec![],
    })
}

/// The units of two answers joined by name: a unit both list is proven alike in what a caller binds and carries each target's own
/// plan; a unit one lists (the stages its library's own form splits the kernel into) stays as it is. The answers share their entry
/// unit, which carries the kernel's name.
fn join_units(
    first: Vec<UnitAnswer>,
    second: Vec<UnitAnswer>,
    key: &str,
    earlier: &[String],
) -> Result<Vec<UnitAnswer>, Refusal> {
    let mut units = first;
    let mut shared = 0;
    let mut lone: Vec<String> = vec![];
    let mut seen: Vec<String> = units.iter().map(|u| u.meta.name.clone()).collect();
    for next in second {
        seen.retain(|name| *name != next.meta.name);
        if let Some(at) = units.iter().position(|u| u.meta.name == next.meta.name) {
            let held = units.remove(at);
            units.insert(at, join_unit(held, next, key, earlier)?);
            shared += 1;
        } else {
            lone.push(next.meta.name.clone());
            units.push(next);
        }
    }
    lone.extend(seen);
    if shared == 0 {
        return Err(bad("merge: the answers list no unit of the same name"));
    }
    // a unit only one answer lists is a stage of its own split of a unit both list
    let entries: Vec<&str> = units
        .iter()
        .filter(|u| !u.texts.is_empty() || !u.meta.targets.is_empty())
        .map(|u| u.meta.name.as_str())
        .collect();
    if let Some(stranger) = lone
        .iter()
        .find(|name| !entries.iter().any(|entry| is_stage_of(entry, name)))
    {
        return Err(bad(format!(
            "merge: the unit {stranger:?} is listed by one answer and is no stage of a unit both list"
        )));
    }
    Ok(units)
}

/// Whether `name` is a unit the library's own split of the kernel `entry` makes: its source unit, or a numbered one (a stage, or a
/// piece of a chain its own fusion row cut).
fn is_stage_of(entry: &str, name: &str) -> bool {
    name.strip_prefix(entry)
        .and_then(|rest| rest.strip_prefix('_'))
        .is_some_and(|rest| {
            rest == "source" || (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// The description of a unit joined from the two answers: what the libraries state of the unit besides the records of their own
/// targets must be the same, and the records of the targets are side by side. The description of each stage a unit lists is
/// joined the same way.
fn join_descriptions(
    first: Option<String>,
    second: Option<String>,
    unit: &str,
) -> Result<Option<String>, Refusal> {
    let (first, second) = match (first, second) {
        (Some(a), Some(b)) => (a, b),
        (None, None) => return Ok(None),
        _ => {
            return Err(bad(format!(
                "merge: only one answer describes the unit {unit:?}"
            )))
        }
    };
    let read = |text: &str| {
        Description::from_json(text).map_err(|why| {
            bad(format!(
                "merge: the description of {unit:?}: {}",
                why.message
            ))
        })
    };
    Ok(Some(
        join_pair(read(&first)?, read(&second)?, unit)?.to_json(),
    ))
}

/// What `other`'s library states of its own text that makes it differ from `joined` without differing in what a caller binds:
/// its digest, the members only its form states, the counts of its finishing step, the marks of its placement and the wide layout
/// of its launch are `plan` members of its targets (`targets`), and `other` is made to state what `joined` states for them.
fn state_per_target(
    joined: &Description,
    check: &mut Description,
    theirs: &mut [(String, TargetEntry)],
) {
    // the digest of a unit is each library's own, whose runtime loads the unit by it: a target whose digest is not the joined
    // description's states it in its plan
    let digest_of = |d: &Description| {
        d.kept
            .iter()
            .find(|(name, _)| name == "digest")
            .map(|(_, digest)| digest.clone())
    };
    if let (Some(held), Some(theirs_digest)) = (digest_of(joined), digest_of(check)) {
        if held != theirs_digest {
            for (_, entry) in theirs.iter_mut() {
                entry.plan = with_member(&entry.plan, "digest", theirs_digest.clone());
            }
            set_kept(check, "digest", Some(held));
        }
    }
    // what a text realises is each target's: the members only a library's own form states differ without making the descriptions
    // differ in what a caller binds
    for name in PLAN_MEMBERS {
        let (ours, other_has) = (kept(joined, name), kept(check, name));
        if ours != other_has {
            for (_, entry) in theirs.iter_mut() {
                entry.plan = with_member_unless_stated(
                    &entry.plan,
                    name,
                    other_has.clone().unwrap_or(J::Null),
                );
            }
            set_kept(check, name, ours);
        }
    }
    // a member whose only difference is a mark one library's own text gives it is the same member, stated per target
    for (name, mark) in ALIKE_BUT_FOR_A_MARK {
        let (ours, other_has) = (kept(joined, name), kept(check, name));
        if ours != other_has
            && ours.as_ref().map(|j| without_key(j, mark))
                == other_has.as_ref().map(|j| without_key(j, mark))
        {
            for (_, entry) in theirs.iter_mut() {
                entry.plan = with_member_unless_stated(
                    &entry.plan,
                    name,
                    other_has.clone().unwrap_or(J::Null),
                );
            }
            set_kept(check, name, ours);
        }
    }
    let (wide_ours, wide_theirs) = (launch_wide(joined), launch_wide(check));
    if wide_ours != wide_theirs {
        let launch = kept(check, "launch").unwrap_or(J::Null);
        for (_, entry) in theirs.iter_mut() {
            entry.plan = with_member_unless_stated(&entry.plan, "launch", launch.clone());
        }
        // the rest of the launch is what a caller binds and stays proven equal
        if launch_bare(joined) == launch_bare(check) {
            let ours = kept(joined, "launch");
            set_kept(check, "launch", ours);
        }
    }
}

/// The description the two descriptions of one unit make: equal but for their targets, which are joined and sorted by id.
fn join_pair(
    mut joined: Description,
    mut other: Description,
    unit: &str,
) -> Result<Description, Refusal> {
    for (ours, theirs) in stage_descriptions(&mut joined)
        .into_iter()
        .zip(stage_descriptions(&mut other))
    {
        let both = join_pair(stage_of(ours)?, stage_of(theirs)?, unit)?;
        *ours = both.to_value();
        *theirs = both.to_value();
    }
    let (own, mut theirs) = (std::mem::take(&mut joined.targets), other.targets.clone());
    let mut check = other;
    check.targets.clear();
    state_per_target(&joined, &mut check, &mut theirs);
    let ordered = |description: &Description| {
        let mut sorted = description.clone();
        sorted.kept.sort_by(|a, b| a.0.cmp(&b.0));
        sorted
    };
    if ordered(&joined).to_json() != ordered(&check).to_json() {
        let (ours, theirs) = (joined.to_value(), check.to_value());
        let mut named: Vec<&str> = ours
            .obj()
            .iter()
            .chain(theirs.obj())
            .map(|(name, _)| &**name)
            .filter(|name| ours.get(name) != theirs.get(name))
            .collect();
        named.dedup();
        return Err(bad(format!(
            "merge: the answers do not describe the unit {unit:?} alike: they differ in {}",
            named.join(", ")
        )));
    }
    joined.targets = own;
    for (id, entry) in theirs {
        if joined.targets.iter().any(|(held, _)| *held == id) {
            return Err(bad(format!(
                "merge: two answers describe the target {id:?} of the unit {unit:?}"
            )));
        }
        joined.targets.push((id, entry));
    }
    // a description keeps its targets by id; the plan's order is the records' and the texts'
    joined.targets.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(joined)
}

/// The member of the meta that a caller binds in which two libraries' metas of one unit differ, none when they are alike in all of
/// them: its name, its scalar type and its address width (what the kernel means is proven in the description, by name; the meta
/// states it by the position of slots, which each library's own slot table decides).
fn differs(a: &UnitMeta, b: &UnitMeta) -> Option<&'static str> {
    let rows: [(&'static str, bool); 3] = [
        ("name", a.name == b.name),
        ("precision", a.precision == b.precision),
        ("address_bytes", a.address_bytes == b.address_bytes),
    ];
    rows.into_iter()
        .find(|(_, alike)| !alike)
        .map(|(member, _)| member)
}

/// The members of a description that only the target's own library states: the stage list and the units a split makes, the digests
/// of the derived units its entries load, and the cells, team planes and wide inputs of its text.
/// Also the counts of the finishing step that only a library's own text gives (a host text counts none).
const PLAN_MEMBERS: [&str; 13] = [
    "host_scratch_bytes",
    "contractions",
    "derived",
    "stages",
    "source",
    "cells",
    "team_planes",
    "held_slots",
    "local_arrays",
    "wide_inputs",
    "step_ops",
    "fp64_ops_ir",
    "entry_counts_finished",
];

/// The members that are the same in two libraries' descriptions but for a key one library's own text adds to some of their
/// records: the digest of a dispatch group's unit (each library's own) and the prior-value mark of a mutable (a placement of the
/// device's).
const ALIKE_BUT_FOR_A_MARK: [(&str, &str); 2] = [("dispatch", "digest"), ("mutables", "prior")];

/// `value` without the member `key` of every record in it.
fn without_key(value: &J, key: &str) -> J {
    match value {
        J::Arr(items) => J::Arr(
            items
                .iter()
                .map(|item| without_key(item, key))
                .collect::<Vec<_>>()
                .into(),
        ),
        J::Obj(members) => J::Obj(
            members
                .iter()
                .filter(|(name, _)| name != key)
                .map(|(name, member)| (name.clone(), without_key(member, key)))
                .collect::<Vec<_>>()
                .into(),
        ),
        other => other.clone(),
    }
}

/// The kept member `name` of `description`.
fn kept(description: &Description, name: &str) -> Option<J> {
    description
        .kept
        .iter()
        .find(|(held, _)| held == name)
        .map(|(_, member)| member.clone())
}

/// Sets the kept member `name` of `description` to `value`, or drops it for none.
fn set_kept(description: &mut Description, name: &str, value: Option<J>) {
    match (
        description.kept.iter().position(|(held, _)| held == name),
        value,
    ) {
        (Some(at), Some(member)) => description.kept[at].1 = member,
        (Some(at), None) => {
            description.kept.remove(at);
        }
        (None, Some(member)) => description.kept.push((name.to_string().into(), member)),
        (None, None) => {}
    }
}

/// The launch of a description without its wide layout.
fn launch_bare(description: &Description) -> Option<J> {
    match kept(description, "launch")? {
        J::Obj(parts) => Some(J::Obj(
            parts
                .iter()
                .filter(|(part, _)| part != "wide")
                .cloned()
                .collect::<Vec<_>>()
                .into(),
        )),
        other => Some(other),
    }
}

/// The wide layout of a description's launch, none when it states none.
fn launch_wide(description: &Description) -> Option<J> {
    kept(description, "launch")?.get("wide").cloned()
}

/// The plan `plan` with the member `name` set to `value` unless the plan states it: what a target's own answer put in its plan was
/// taken before anything was left off the surface, and the surface's value of it is the less.
fn with_member_unless_stated(plan: &J, name: &str, value: J) -> J {
    if plan.get(name).is_some() {
        plan.clone()
    } else {
        with_member(plan, name, value)
    }
}

/// The plan `plan` with the member `name` set to `value`.
fn with_member(plan: &J, name: &str, value: J) -> J {
    let mut members: Vec<(std::borrow::Cow<'static, str>, J)> = match plan {
        J::Obj(held) => held.iter().cloned().collect(),
        _ => vec![],
    };
    members.retain(|(held, _)| held != name);
    members.push((name.to_string().into(), value));
    J::Obj(members.into())
}

/// The description a stage lists.
fn stage_of(value: &J) -> Result<Description, Refusal> {
    Description::from_value(value)
        .map_err(|why| bad(format!("merge: a stage's description: {}", why.message)))
}

/// The descriptions of the stages `description` lists, in their order; none for a unit that lists no stages.
fn stage_descriptions(description: &mut Description) -> Vec<&mut J> {
    let Some((_, J::Arr(stages))) = description
        .kept
        .iter_mut()
        .find(|(name, _)| name == "stages")
    else {
        return vec![];
    };
    stages
        .to_mut()
        .iter_mut()
        .filter_map(|stage| match stage {
            J::Obj(members) => members
                .to_mut()
                .iter_mut()
                .find(|(name, _)| name == "description")
                .map(|(_, own)| own),
            _ => None,
        })
        .collect()
}

/// States what the build is in a unit's description, and in that of each stage it lists: the backend that loads the unit and the
/// costs its dispatches are priced with.
fn state_build(text: &str, loads: Option<&str>, costs: &Json) -> Result<String, Refusal> {
    let costs = codec::json::parse(&costs.to_text())
        .map_err(|why| bad(format!("merge: the dispatch costs: {why}")))?;
    let mut description = Description::from_json(text)
        .map_err(|why| bad(format!("merge: a description: {}", why.message)))?;
    state_in(&mut description, loads.unwrap_or_default(), &costs)?;
    Ok(description.to_json())
}

/// Sets `loads` and the dispatch `costs` of `description` and of every stage description it lists.
fn state_in(description: &mut Description, loads: &str, costs: &J) -> Result<(), Refusal> {
    for own in stage_descriptions(description) {
        let mut stage = stage_of(own)?;
        state_in(&mut stage, loads, costs)?;
        *own = stage.to_value();
    }
    for (_, entry) in &mut description.targets {
        let J::Obj(members) = &mut entry.plan else {
            continue;
        };
        let Some((_, J::Arr(stages))) = members
            .to_mut()
            .iter_mut()
            .find(|(name, _)| name == "stages")
        else {
            continue;
        };
        for stage in stages.to_mut().iter_mut() {
            let J::Obj(parts) = stage else { continue };
            let Some((_, own)) = parts
                .to_mut()
                .iter_mut()
                .find(|(name, _)| name == "description")
            else {
                continue;
            };
            let mut inner = stage_of(own)?;
            state_in(&mut inner, loads, costs)?;
            *own = inner.to_value();
        }
    }
    description.loads = loads.to_string();
    description
        .kept
        .retain(|(name, _)| name != "dispatch_costs");
    description
        .kept
        .push(("dispatch_costs".into(), costs.clone()));
    Ok(())
}

/// Joins the unit of an earlier target's answer with the same unit of a later one (the library of the target `key`): the texts side by
/// side, and the records of the two targets under the one meta, which must be the same in what a caller binds. A target whose own
/// meta differs from the first's states it as the plan of its record, so the meta it reads (`UnitMeta::for_target`) is its own,
/// the launch block included. A unit a library writes no text for (the source of a split, whose stages are that library's own) still has a record of its
/// target, so the library of that target embeds its own stages.
fn join_unit(
    first: UnitAnswer,
    second: UnitAnswer,
    key: &str,
    earlier: &[String],
) -> Result<UnitAnswer, Refusal> {
    let name = first.meta.name.clone();
    // what a caller binds is the same in every library; the rest of the meta is each target's plan
    if let Some(member) = differs(&first.meta, &second.meta) {
        return Err(bad(format!(
            "merge: the answers do not lower the unit {name:?} to one meta: they differ in {member}"
        )));
    }
    let mut merged = first.meta.clone();
    let mut check = second.meta.clone();
    let (own, mut theirs) = (
        std::mem::take(&mut merged.targets),
        std::mem::take(&mut check.targets),
    );
    if merged == check {
        merged.targets = own;
    } else {
        // the libraries lower the unit differently: the first's is the unit's own, the second's is its target's plan
        merged = first.meta.clone();
        // the targets of the earlier answers that have no record of the unit read it as it stands: they have a record too, so that
        // each target has the entry of the unit it names the units of
        let held: Vec<String> = merged.targets.iter().map(|r| r.key.clone()).collect();
        for id in earlier
            .iter()
            .filter(|id| !id.is_empty() && !held.contains(id))
        {
            merged.targets.push(TargetRecord {
                key: id.clone(),
                ..TargetRecord::default()
            });
        }
        if theirs.is_empty() {
            theirs.push(TargetRecord {
                key: key.to_string(),
                ..TargetRecord::default()
            });
        }
        for record in &mut theirs {
            record.plan = record.plan.take().or_else(|| Some(second.meta.plan()));
        }
    }
    for record in theirs {
        if merged.targets.iter().any(|held| held.key == record.key) {
            return Err(bad(format!(
                "merge: two answers state a record of the target {:?} for the unit {name:?}",
                record.key
            )));
        }
        merged.targets.push(record);
    }
    let mut texts = first.texts;
    texts.extend(second.texts);
    let mut defines = first.defines;
    defines.extend(second.defines);
    let description = join_descriptions(first.description, second.description, &name)?;
    Ok(UnitAnswer {
        own_form: None,
        local: HeldFrame::default(),
        texts,
        meta: merged,
        defines,
        contraction: first.contraction,
        description,
    })
}

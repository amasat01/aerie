//! The merge of the answers of the libraries of one build: each library lowered the kernel for its own target, and the merge
//! returns the one answer a single library serving every target would have given.
use super::meta_c;
use super::request::{texts, BuildCall, KernelAnswer, UnitAnswer};
use super::unit_meta::{UnitMeta, Wire};
use aerie_record::description::Description;
use aerie_record::plan::Plan;
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, Refusal};
use codec::json::J;

/// The one answer over the answers of a build's libraries. The input is `{"plan": <the plan>, "answers": [<answer>, ...]}`: the
/// plan as `record::plan` states it, and the answers as the libraries returned them, in any order. Each library states the record
/// of its own target of every unit (the members that differ between targets); every other member must be the same in all the
/// answers, else the libraries did not lower to one cut and the merge is refused by the unit it differs in. The records and the
/// texts of a unit are in the plan's library order (its steps, the leader first), whatever order the answers came in, and the C
/// source of the meta is written again over the merged units.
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
    found.sort_by_key(|answer| place(&order, &key_of(answer)));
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
    let mut merged = found.remove(0);
    for next in found {
        merged = join(merged, next)?;
    }
    // the merged answer always states the record: a build with no device states it with every member unstated
    let costs = merged
        .dispatch_costs
        .get_or_insert_with(Default::default)
        .put();
    for unit in &mut merged.units {
        unit.meta
            .targets
            .sort_by_key(|record| place(&order, &record.key));
        unit.texts.sort_by_key(|text| place(&order, &text.key));
        if let Some(description) = &unit.description {
            let stated = state_build(description, plan.loads_backend.as_deref(), &costs)?;
            unit.description = Some(stated);
        }
    }
    merged.peer = None;
    merged.machine = None;
    merged.builds = builds_of(&merged, &plan, &machines)?;
    let metas: Vec<&UnitMeta> = merged.units.iter().map(|u| &u.meta).collect();
    merged.meta_source = meta_c::source(&metas)?;
    Ok(merged.to_json())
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
            let text = unit
                .texts
                .iter()
                .find(|text| text.key == step.target)
                .ok_or_else(|| {
                    bad(format!(
                        "merge: the unit {:?} has no text for the target {:?}",
                        unit.meta.name, step.target
                    ))
                })?;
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
            // answer, as its library answered it), `defines`, `opt_level`, `block`.
            let ask = Json::Obj(vec![
                ("name".into(), Json::Str(unit.meta.name.clone())),
                ("key".into(), Json::Str(text.key.clone())),
                ("text".into(), Json::Str(text.text.clone())),
                ("meta".into(), unit.meta.put()),
                ("machine".into(), Json::Str(machine.clone())),
                ("defines".into(), texts(&defines)),
                (
                    "opt_level".into(),
                    Json::Str(merged.build.opt_level.clone()),
                ),
                (
                    "block".into(),
                    merged
                        .build
                        .block
                        .map_or(Json::Null, |b| Json::Num(b.to_string())),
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

/// The place of the target `id` in the plan's library order; a target the plan does not name goes last.
fn place(order: &[&str], id: &str) -> usize {
    order
        .iter()
        .position(|step| *step == id)
        .unwrap_or(order.len())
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

/// Joins the answer of an earlier target with the answer of a later one.
fn join(first: KernelAnswer, second: KernelAnswer) -> Result<KernelAnswer, Refusal> {
    if first.units.len() != second.units.len() {
        return Err(bad(format!(
            "merge: the answers hold {} and {} units",
            first.units.len(),
            second.units.len()
        )));
    }
    if first.build != second.build {
        return Err(bad("merge: the answers carry different build settings"));
    }
    if first.working_set_bytes != second.working_set_bytes {
        return Err(bad(
            "merge: the answers differ in the library record or the working set",
        ));
    }
    let units = first
        .units
        .into_iter()
        .zip(second.units)
        .map(|(a, b)| join_unit(a, b))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(KernelAnswer {
        units,
        meta_source: first.meta_source,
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
        peer: None,
        build: first.build,
        machine: None,
        builds: vec![],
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
    let (own, theirs) = (std::mem::take(&mut joined.targets), other.targets.clone());
    let mut check = other;
    check.targets.clear();
    if joined.to_json() != check.to_json() {
        return Err(bad(format!(
            "merge: the answers do not describe the unit {unit:?} alike"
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
    description.loads = loads.to_string();
    description
        .kept
        .retain(|(name, _)| name != "dispatch_costs");
    description
        .kept
        .push(("dispatch_costs".into(), costs.clone()));
    Ok(())
}

/// Joins the unit of an earlier target's answer with the same unit of a later one: the texts side by side, and the records of the
/// two targets under the one meta, which must otherwise be the same.
fn join_unit(first: UnitAnswer, second: UnitAnswer) -> Result<UnitAnswer, Refusal> {
    let name = first.meta.name.clone();
    let mut merged = first.meta.clone();
    let mut check = second.meta.clone();
    // the block is the launch of the one target that fixes it: the other states none
    let block = first.meta.launch.block.max(second.meta.launch.block);
    for meta in [&mut merged, &mut check] {
        if meta.launch.block == 0 || meta.launch.block == block {
            meta.launch.block = block;
        }
    }
    merged.flags |= second.meta.flags;
    check.flags |= first.meta.flags;
    let (own, theirs) = (
        std::mem::take(&mut merged.targets),
        std::mem::take(&mut check.targets),
    );
    if merged != check {
        return Err(bad(format!(
            "merge: the answers do not lower the unit {name:?} to one meta"
        )));
    }
    merged.targets = own;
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
    // the device card chooses the route of a contraction, so the later (device) answer's record wins over the host default
    let contraction = second.contraction.or(first.contraction);
    let description = join_descriptions(first.description, second.description, &name)?;
    Ok(UnitAnswer {
        own_form: None,
        texts,
        meta: merged,
        defines,
        contraction,
        description,
    })
}

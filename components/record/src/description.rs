//! The unit description: what one unit is, for a binder. The lowering fills it per unit before a build; the publish of a
//! build adds, under each target the unit was built for, what that build made. The description is JSON with no version
//! member; a member it does not state is refused by name, so a reader never meets a member it cannot place.
use crate::json::{emit, python_list, quote};
use crate::refusal::{not_json, Refusal};
use codec::json::{parse, J};
use std::borrow::Cow;

/// The members the lowering renders as the binder reads them today, under their names and meanings; their values are the
/// lowering's to fill and the binder's to read, and the record carries them as given.
pub const KEPT: [&str; 67] = [
    "exec_access",
    "exec_op",
    "precision",
    "kernel",
    "params",
    "mutables",
    "arg_widths",
    "arg_shapes",
    "arg_dtypes",
    "slot_shapes",
    "wide_inputs",
    "plane_outputs",
    "zeroed_outputs",
    "dispatch",
    "planes_written",
    "plane_names",
    "buffers",
    "arg_spec",
    "arg_mirrors",
    "terminated_readonly",
    "finish",
    "param_planes",
    "steps_plane",
    "cell_plane",
    "cells",
    "companions",
    "counts",
    "winners",
    "gradient_of",
    "run_stores",
    "adjoint_like",
    "cotangent_of",
    "next_of",
    "tangent_of",
    "gather_mats",
    "broadcast",
    "step_ops",
    "fp64_ops_ir",
    "entry_counts_finished",
    "launch",
    "sorted_inputs",
    "index_planes",
    "plane_meta",
    "records",
    "rows",
    "param_shapes",
    "unused_planes",
    "digest",
    "lanes",
    "derivative",
    "plane_axes",
    "dispatch_costs",
    "refine_planes",
    "time_planes",
    "contractions",
    "stages",
    "source",
    "team_planes",
    "keyed",
    "cell_row",
    "slots",
    "scatter_chunks",
    "derived",
    "door_made",
    "held_slots",
    "local_arrays",
    "host_scratch_bytes",
];

/// What a build made of a unit for one target: written by the publish of the build, absent before it.
#[derive(Debug, Clone)]
pub struct Built {
    /// The format of what the target's build made.
    pub format: String,
    /// The figures the build's tools stated.
    pub figures: J,
    /// What the build measured of the unit's launch (`null` when nothing was measured).
    pub measured: J,
    /// What the target's machine stated of itself for the build.
    pub stated: J,
    /// The seconds the build call took (`null` when it did not state them). Never part of the build's key.
    pub seconds: J,
    /// What the build's compiler said while it succeeded, warnings and notes as text (`null` when it kept none). The command
    /// it ran is not kept: it holds the machine's paths.
    pub complaint: J,
}

/// What one target makes of a unit, as the library serving that target states it.
#[derive(Debug, Clone)]
pub struct TargetEntry {
    /// The entry the target's code is called by, when the target has one.
    pub entry: Option<String>,
    /// The target's thread box of the launch (`null` for none).
    pub thread_box: J,
    /// The target's reverse steps table (`null` for none).
    pub steps_reverse: J,
    /// The facts the serving library states of the unit, by name.
    pub facts: J,
    /// The threads of a block of a form only this target's library writes (`null` for none): the launch of the unit on this target.
    pub block: J,
    /// The team of that block, `{threads, lanes, warps}` (`null` for none).
    pub team: J,
    /// What this target's unit is where the target's library lowers it differently from the shared description: the members of
    /// the description that this target states in place of the shared ones (its stage list, its units, its scratch), `null` when the
    /// shared description is the target's own.
    pub plan: J,
    /// What the build made, once the unit is built.
    pub built: Option<Built>,
}

/// One unit's description.
#[derive(Debug, Clone)]
pub struct Description {
    /// The members of [`KEPT`] the unit states, in the order written.
    pub kept: Vec<(Cow<'static, str>, J)>,
    /// The width of an element index of the unit: 4 or 8 bytes.
    pub address_bytes: i32,
    /// The planes the kernel reads before it writes them, sorted.
    pub reads_first: Vec<String>,
    /// Every plane the kernel binds, over all its stages and group members, sorted.
    pub planes: Vec<String>,
    /// The backend whose runtime door loads the unit, as a user reads its name.
    pub loads: String,
    /// The record of each target of the build, sorted by target id.
    pub targets: Vec<(String, TargetEntry)>,
}

/// The members a target's record states before a build.
const TARGET_MEMBERS: [&str; 7] = [
    "entry",
    "box",
    "steps_reverse",
    "facts",
    "block",
    "team",
    "plan",
];
/// The members the publish of a build adds to a target's record.
const BUILT_MEMBERS: [&str; 6] = [
    "format",
    "figures",
    "measured",
    "stated",
    "seconds",
    "complaint",
];

impl Description {
    /// The description as JSON text: the kept members in their order, then `address_bytes`, `reads_first`, `planes`,
    /// `loads` and `targets`.
    #[must_use]
    pub fn to_json(&self) -> String {
        emit(&self.to_value())
    }

    /// The description as a JSON value.
    #[must_use]
    pub fn to_value(&self) -> J {
        let texts =
            |items: &[String]| J::Arr(items.iter().map(|i| J::Str(i.clone().into())).collect());
        let mut members = self.kept.clone();
        members.push((
            "address_bytes".into(),
            J::Num(f64::from(self.address_bytes)),
        ));
        members.push(("reads_first".into(), texts(&self.reads_first)));
        members.push(("planes".into(), texts(&self.planes)));
        members.push(("loads".into(), J::Str(self.loads.clone().into())));
        let targets = self
            .targets
            .iter()
            .map(|(id, entry)| (id.clone().into(), entry.to_value()))
            .collect();
        members.push(("targets".into(), J::Obj(targets)));
        J::Obj(members.into())
    }

    /// The description `text` states.
    ///
    /// # Errors
    /// A sentence naming the member: one the description does not state, an added member absent, a value outside its rule.
    pub fn from_json(text: &str) -> Result<Self, Refusal> {
        Self::from_value(&parse(text).map_err(|why| not_json("unit description", &why))?)
    }

    /// The description the JSON value `value` states.
    ///
    /// # Errors
    /// As [`Description::from_json`].
    pub fn from_value(value: &J) -> Result<Self, Refusal> {
        let J::Obj(members) = value else {
            return Err(Refusal::bad_request("a unit description is a JSON object"));
        };
        crate::json::once(value, "a unit description")?;
        let mut kept = vec![];
        let (mut address_bytes, mut reads_first, mut planes, mut loads, mut targets) =
            (None, None, None, None, None);
        for (name, member) in members.iter() {
            match &**name {
                "address_bytes" => address_bytes = Some(address_width(member)?),
                "reads_first" => reads_first = Some(sorted_names("reads_first", member)?),
                "planes" => planes = Some(sorted_names("planes", member)?),
                "loads" => loads = Some(text_of("loads", member)?),
                "targets" => targets = Some(target_entries(member)?),
                kept_name if KEPT.contains(&kept_name) => {
                    check_kept(kept_name, member)?;
                    kept.push((name.clone(), member.clone()));
                }
                "schema_version" => return Err(zero_seven_sidecar(value, member)),
                other => {
                    return Err(Refusal::bad_request(format!(
                        "{} is not a member of a unit description",
                        quote(other)
                    )))
                }
            }
        }
        let stated =
            |name: &str| Refusal::bad_request(format!("a unit description states {}", quote(name)));
        Ok(Description {
            kept,
            address_bytes: address_bytes.ok_or_else(|| stated("address_bytes"))?,
            reads_first: reads_first.ok_or_else(|| stated("reads_first"))?,
            planes: planes.ok_or_else(|| stated("planes"))?,
            loads: loads.ok_or_else(|| stated("loads"))?,
            targets: targets.ok_or_else(|| stated("targets"))?,
        })
    }
}

impl TargetEntry {
    /// The target's record as a JSON value: the members before a build, then the build's.
    fn to_value(&self) -> J {
        let mut members = vec![
            (
                "entry".into(),
                self.entry.clone().map_or(J::Null, |e| J::Str(e.into())),
            ),
            ("box".into(), self.thread_box.clone()),
            ("steps_reverse".into(), self.steps_reverse.clone()),
            ("facts".into(), self.facts.clone()),
        ];
        for (name, value) in [
            ("block", &self.block),
            ("team", &self.team),
            ("plan", &self.plan),
        ] {
            if !matches!(value, J::Null) {
                members.push((name.into(), value.clone()));
            }
        }
        if let Some(built) = &self.built {
            members.push(("format".into(), J::Str(built.format.clone().into())));
            members.push(("figures".into(), built.figures.clone()));
            members.push(("measured".into(), built.measured.clone()));
            members.push(("stated".into(), built.stated.clone()));
            members.push(("seconds".into(), built.seconds.clone()));
            members.push(("complaint".into(), built.complaint.clone()));
        }
        J::Obj(members.into())
    }

    /// The record of target `id` the JSON value `value` states.
    fn from_value(id: &str, value: &J) -> Result<Self, Refusal> {
        let whose = format!("the description of target {}", quote(id));
        let J::Obj(members) = value else {
            return Err(Refusal::bad_request(format!("{whose} is a JSON object")));
        };
        if let Some((other, _)) = members
            .iter()
            .find(|(n, _)| !TARGET_MEMBERS.contains(&&**n) && !BUILT_MEMBERS.contains(&&**n))
        {
            return Err(Refusal::bad_request(format!(
                "{} is not a member of {whose}",
                quote(other)
            )));
        }
        let member = |name: &str| members.iter().find(|(n, _)| n == name).map(|(_, v)| v);
        let stated = |name: &str| {
            member(name)
                .cloned()
                .ok_or_else(|| Refusal::bad_request(format!("{whose} states {}", quote(name))))
        };
        let entry = match stated("entry")? {
            J::Null => None,
            J::Str(entry) => Some(entry.into_owned()),
            other => {
                return Err(Refusal::bad_request(format!(
                    "{whose} states an entry that is no text: {}",
                    emit(&other)
                )))
            }
        };
        let facts = stated("facts")?;
        if !matches!(facts, J::Obj(_)) {
            return Err(Refusal::bad_request(format!(
                "{whose} states facts that are no JSON object: {}",
                emit(&facts)
            )));
        }
        let built = match BUILT_MEMBERS.iter().filter(|m| member(m).is_some()).count() {
            0 => None,
            6 => Some(Built {
                format: text_of("format", &stated("format")?)?,
                figures: stated("figures")?,
                measured: stated("measured")?,
                stated: stated("stated")?,
                seconds: stated("seconds")?,
                complaint: stated("complaint")?,
            }),
            _ => {
                return Err(Refusal::bad_request(format!(
                    "{whose} states format, figures, measured, stated, seconds and complaint together or none of them"
                )))
            }
        };
        Ok(TargetEntry {
            entry,
            thread_box: stated("box")?,
            steps_reverse: stated("steps_reverse")?,
            facts,
            block: member("block").cloned().unwrap_or(J::Null),
            team: member("team").cloned().unwrap_or(J::Null),
            plan: member("plan").cloned().unwrap_or(J::Null),
            built,
        })
    }
}

/// The address width `value` states: 4 or 8.
fn address_width(value: &J) -> Result<i32, Refusal> {
    // a number's JSON text is its whole value: "4" and "8" are the two widths, "4.5" and "\"4\"" are not
    match (value, emit(value).as_str()) {
        (J::Num(_), "4") => Ok(4),
        (J::Num(_), "8") => Ok(8),
        (other, _) => Err(Refusal::bad_request(format!(
            "a unit description's address_bytes is 4 or 8, not {}",
            emit(other)
        ))),
    }
}

/// The text the member `name` states.
fn text_of(name: &str, value: &J) -> Result<String, Refusal> {
    value.str().map(str::to_string).ok_or_else(|| {
        Refusal::bad_request(format!(
            "a unit description's {name} is a text, not {}",
            emit(value)
        ))
    })
}

/// The sorted, unique list of names the member `name` states.
fn sorted_names(name: &str, value: &J) -> Result<Vec<String>, Refusal> {
    let J::Arr(items) = value else {
        return Err(Refusal::bad_request(format!(
            "a unit description's {name} is a list of names"
        )));
    };
    let names: Option<Vec<&str>> = items.iter().map(J::str).collect();
    let Some(names) = names else {
        return Err(Refusal::bad_request(format!(
            "a unit description's {name} is a list of names"
        )));
    };
    if names.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(Refusal::bad_request(format!(
            "a unit description's {name} are sorted and unique: {}",
            python_list(&names)
        )));
    }
    Ok(names.into_iter().map(str::to_string).collect())
}

/// The refusal of a document that states `schema_version`, which only a sidecar of the 0.7 line does: the unit is named by
/// its `kernel` where the document states one.
fn zero_seven_sidecar(document: &J, version: &J) -> Refusal {
    let whose = document.get("kernel").and_then(J::str).map_or_else(
        || "a unit description".to_string(),
        |name| format!("unit {}", quote(name)),
    );
    Refusal::bad_request(format!(
        "{whose} states schema_version {}: a 0.7 sidecar; this release reads unit descriptions of schema v2; build again",
        emit(version)
    ))
}

/// The members a team plane states: its element type and size, and as the plane needs them its layout, keys, target slot,
/// once mark and fill.
const TEAM_PLANE_MEMBERS: [&str; 7] = [
    "dtype",
    "size",
    "layout",
    "keys",
    "per_target",
    "once",
    "fill",
];

/// A team plane states only [`TEAM_PLANE_MEMBERS`]; any other member is refused by name with the members it may state.
fn check_team_plane(plane: &J) -> Result<(), Refusal> {
    let J::Obj(members) = plane else {
        return Ok(());
    };
    match members
        .iter()
        .find(|(m, _)| !TEAM_PLANE_MEMBERS.contains(&&**m))
    {
        None => Ok(()),
        Some((m, _)) => Err(Refusal::bad_request(format!(
            "{} is not a member of a team plane (a team plane states {})",
            quote(m),
            TEAM_PLANE_MEMBERS.join(", ")
        ))),
    }
}

/// The target records the member `targets` states, sorted by id.
fn target_entries(value: &J) -> Result<Vec<(String, TargetEntry)>, Refusal> {
    let J::Obj(entries) = value else {
        return Err(Refusal::bad_request(
            "a unit description's targets are a JSON object by target id",
        ));
    };
    if entries.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        let ids: Vec<&str> = entries.iter().map(|(id, _)| &**id).collect();
        return Err(Refusal::bad_request(format!(
            "a unit description's targets are sorted by id and unique: {}",
            python_list(&ids)
        )));
    }
    entries
        .iter()
        .map(|(id, entry)| Ok((id.to_string(), TargetEntry::from_value(id, entry)?)))
        .collect()
}

/// The rules the record holds a kept member to: a launch states no box (a target's box is in its record), and a stage's
/// own description is a description.
fn check_kept(name: &str, value: &J) -> Result<(), Refusal> {
    match name {
        "launch" if value.get("box").is_some() => Err(Refusal::bad_request(
            "a unit description's launch states no box: a target's box is targets.<id>.box",
        )),
        "team_planes" => {
            if let J::Obj(planes) = value {
                planes
                    .iter()
                    .try_for_each(|(_, plane)| check_team_plane(plane))?;
            }
            Ok(())
        }
        "stages" => {
            for stage in value.arr() {
                let own = stage.get("description").ok_or_else(|| {
                    Refusal::bad_request("a unit description's stage states no description")
                })?;
                Description::from_value(own)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

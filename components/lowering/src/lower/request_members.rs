//! The members of a request that describe the kernel to a binder and the build to a toolkit: the derivative the kernel is, the
//! planes it reads before it writes them, the lanes of a fused entry, and what each build ask copies from the request. The
//! lowering decides nothing from them; it copies them into the description and the build asks.
use super::request::{list_of, text_of, texts, wrong, DeclaredSlot};
use aether_writers::contract::Json;
use aether_writers::refuse::{bad, Refusal};

/// The kinds of derivative a kernel can be.
const DERIVATIVE_KINDS: [&str; 2] = ["Vjp", "Jvp"];

/// What a derivative kernel is: its kind, the inputs it differentiates by, the kernel it differentiates and that kernel's unit.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivativeTag {
    /// `Vjp` or `Jvp`.
    pub kind: String,
    /// The planes the derivative is taken with respect to.
    pub wrt: Vec<String>,
    /// The name of the primal kernel.
    pub primal: String,
    /// The digest (64 hex digits) of the primal's unit, when it has one.
    pub primal_unit: Option<String>,
    /// The record of a derivative taken across the kernel's switches (its rule, width and the cells of its switch counts), which
    /// the binder reads and the lowering copies unread: an object, when the derivative has one.
    pub jump: Option<Json>,
    /// The reverse choice of a derivative over a fused step (its choice and the steps it fuses), which the binder reads and the
    /// lowering copies unread: an object, when the derivative has one.
    pub steps_reverse: Option<Json>,
}

/// One lane of a fused entry: its name, its slots as `(role, name)` pairs and its digest (64 hex digits).
#[derive(Debug, Clone, PartialEq)]
pub struct FusedLane {
    /// The lane's kernel.
    pub name: String,
    /// The lane's slots.
    pub slots: Vec<(String, String)>,
    /// The lane's digest.
    pub digest: String,
}

/// What the build asks copy from the request: the defines and the optimisation level the user stated, and the threads per block
/// of a device build. An empty level is the toolkit's own.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BuildAsk {
    /// The macros the compile defines, as `NAME` or `NAME=value`.
    pub defines: Vec<String>,
    /// The optimisation level word.
    pub opt_level: String,
    /// The threads per block, when the user fixed them.
    pub block: Option<i64>,
}

/// The macros that set the width of the address type, which the unit states and a user's define must not.
const ADDRESS_WIDTH_MACROS: [&str; 3] =
    ["RAPTOR_ADDRESS_BITS", "AETHER_INDEX_T", "EAGLE_ABI_INDEX_T"];

/// Refuses a define that names no macro, and one that sets the address width: the name of the macro of `define`, with or without a
/// leading `-D` and a value.
fn refuse_address_width(define: &str) -> Result<(), Refusal> {
    let name = define.strip_prefix("-D").unwrap_or(define);
    let name = name
        .split_once('=')
        .map_or(name, |(macro_name, _)| macro_name);
    if name.is_empty() {
        return Err(bad(format!("lower: the define '{define}' names no macro")));
    }
    if ADDRESS_WIDTH_MACROS.contains(&name) {
        return Err(bad(format!(
            "lower: the define '{define}' sets the address width, which the unit states (address_bytes); state index_width=64 on the kernel"
        )));
    }
    Ok(())
}

/// Whether `text` is a digest: 64 lower-case hex digits.
fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The members of an object, refused when one is not in `known` or one of `required` is absent.
fn members<'a>(
    json: &'a Json,
    key: &str,
    known: &[&str],
    required: &[&str],
) -> Result<&'a [(String, Json)], Refusal> {
    let Json::Obj(items) = json else {
        return Err(wrong(key, "not an object"));
    };
    if let Some((name, _)) = items
        .iter()
        .find(|(name, _)| !known.contains(&name.as_str()))
    {
        return Err(wrong(
            key,
            &format!("the member {name:?} is not one of {known:?}"),
        ));
    }
    for (at, (name, _)) in items.iter().enumerate() {
        if items[..at].iter().any(|(seen, _)| seen == name) {
            return Err(wrong(key, &format!("the member {name:?} is stated twice")));
        }
    }
    if let Some(name) = required
        .iter()
        .find(|r| !items.iter().any(|(n, _)| n == *r))
    {
        return Err(wrong(key, &format!("the member {name:?} is missing")));
    }
    Ok(items)
}

/// The value under `name` of an object's members.
fn member<'a>(items: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
    items.iter().find(|(n, _)| n == name).map(|(_, v)| v)
}

/// The names of the planes the kernel reads before it writes them: sorted, each once.
pub(super) fn reads_first_read(json: &Json) -> Result<Vec<String>, Refusal> {
    sorted_names(json, "reads_first")
}

/// The names of the planes the kernel stores once for the whole run (no sample owns them): sorted, each once.
pub(super) fn run_stores_read(json: &Json) -> Result<Vec<String>, Refusal> {
    sorted_names(json, "run_stores")
}

/// A list of plane names under `key`, sorted with each name once.
fn sorted_names(json: &Json, key: &str) -> Result<Vec<String>, Refusal> {
    let names = list_of(json, key, |n| text_of(n, key))?;
    if names.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(wrong(key, "not sorted with each name once"));
    }
    Ok(names)
}

/// The forms a group of declared planes takes: the fields of one record parameter, or the offsets and values of one rows
/// parameter.
const GROUP_FORMS: [&str; 2] = ["Record", "Rows"];
/// The members of the request's `refine`: the time plane, the step plane, the time at the launch's start and the partial step.
const REFINE_MEMBERS: [&str; 4] = ["time", "step", "t0", "tau"];

/// What a declared plane states for a binder only: whether it is a sorted index input, its opaque notes and the parameter group
/// it is a field of. The lowering copies these into the description and reads only `sorted`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlaneFacts {
    /// Whether the plane is an index input declared sorted.
    pub sorted: bool,
    /// The opaque notes of an annotated plane, by key, in the order stated.
    pub notes: Vec<(String, String)>,
    /// The parameter and field the plane is, when it is one field of a grouped parameter, and the group's form.
    pub group: Option<PlaneGroup>,
}

/// One field of a grouped parameter: the parameter, the field and the form of the group (`Record` or `Rows`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneGroup {
    /// The parameter the plane is a field of.
    pub parameter: String,
    /// The field the plane is.
    pub field: String,
    /// `Record` or `Rows`.
    pub form: String,
}

/// The planes of the refine entry of a kernel that declares a time step, as the caller names them. None of them need be a plane
/// the kernel binds: they are names a binder reads, never slots, and the lowering copies them into the description unread.
#[derive(Debug, Clone, PartialEq)]
pub struct RefinePlanes {
    /// The time plane.
    pub time: String,
    /// The step plane.
    pub step: String,
    /// The time at the launch's start.
    pub t0: String,
    /// The partial step.
    pub tau: String,
}

/// The request's `refine`: the four plane names, each stated and none empty.
pub(super) fn refine_read(json: &Json) -> Result<RefinePlanes, Refusal> {
    let items = members(json, "refine", &REFINE_MEMBERS, &REFINE_MEMBERS)?;
    let name = |key: &str| {
        let at = format!("refine {key}");
        let plane = text_of(member(items, key).unwrap_or(&Json::Null), &at)?;
        if plane.is_empty() {
            return Err(wrong(&at, "names no plane"));
        }
        Ok(plane)
    };
    Ok(RefinePlanes {
        time: name("time")?,
        step: name("step")?,
        t0: name("t0")?,
        tau: name("tau")?,
    })
}

impl RefinePlanes {
    /// The request member's spelling.
    pub(super) fn write(&self) -> Json {
        let pairs = [
            ("time", &self.time),
            ("step", &self.step),
            ("t0", &self.t0),
            ("tau", &self.tau),
        ];
        Json::Obj(
            pairs
                .into_iter()
                .map(|(key, plane)| (key.to_string(), Json::Str(plane.clone())))
                .collect(),
        )
    }
}

impl PlaneFacts {
    /// The facts the declared slot `name` states under the members `sorted`, `notes` and `group` (each optional).
    pub(super) fn read(
        name: &str,
        sorted: Option<&Json>,
        notes: Option<&Json>,
        group: Option<&Json>,
    ) -> Result<PlaneFacts, Refusal> {
        let at = |member: &str| format!("slot {name:?} {member}");
        let sorted = match sorted {
            None => false,
            Some(Json::Bool(flag)) => *flag,
            Some(_) => return Err(wrong(&at("sorted"), "not true or false")),
        };
        let notes = match notes {
            None => vec![],
            Some(json) => {
                let items = members_any(json, &at("notes"))?;
                items
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), text_of(value, &at("notes"))?)))
                    .collect::<Result<_, Refusal>>()?
            }
        };
        let group = group
            .map(|json| {
                let key = at("group");
                let items = members(
                    json,
                    &key,
                    &["parameter", "field", "form"],
                    &["parameter", "field", "form"],
                )?;
                let text = |m: &str| text_of(member(items, m).unwrap_or(&Json::Null), &key);
                let form = text("form")?;
                if !GROUP_FORMS.contains(&form.as_str()) {
                    return Err(wrong(
                        &key,
                        &format!("the form {form:?} is not one of {GROUP_FORMS:?}"),
                    ));
                }
                Ok(PlaneGroup {
                    parameter: text("parameter")?,
                    field: text("field")?,
                    form,
                })
            })
            .transpose()?;
        Ok(PlaneFacts {
            sorted,
            notes,
            group,
        })
    }

    /// The members the facts add to a declared slot's spelling; none at their defaults.
    pub(super) fn write(&self, o: &mut Vec<(String, Json)>) {
        if self.sorted {
            o.push(("sorted".into(), Json::Bool(true)));
        }
        if !self.notes.is_empty() {
            let notes = self
                .notes
                .iter()
                .map(|(k, v)| (k.clone(), Json::Str(v.clone())));
            o.push(("notes".into(), Json::Obj(notes.collect())));
        }
        if let Some(g) = &self.group {
            o.push((
                "group".into(),
                Json::Obj(vec![
                    ("parameter".into(), Json::Str(g.parameter.clone())),
                    ("field".into(), Json::Str(g.field.clone())),
                    ("form".into(), Json::Str(g.form.clone())),
                ]),
            ));
        }
    }
}

/// Refuses a declared slot of `member` that is stated twice with one role and name. A plane both read and written is one name
/// under two roles, and a plane several bodies of a chain bind is declared in each.
pub(super) fn slots_stated_once(declared: &[DeclaredSlot]) -> Result<(), Refusal> {
    for (at, slot) in declared.iter().enumerate() {
        if declared[..at]
            .iter()
            .any(|held| held.name == slot.name && held.role == slot.role)
        {
            return Err(bad(format!(
                "slot {:?} is stated twice as a {:?}",
                slot.name, slot.role
            )));
        }
    }
    Ok(())
}

/// Refuses the plane facts of `request`'s declared slots that contradict one another: a parameter stated under both forms, a
/// field stated by two planes, and a group naming no parameter or no field. The same plane declared by several bodies states the
/// same fact.
pub(super) fn plane_facts_agree(slots: &[&DeclaredSlot]) -> Result<(), Refusal> {
    let grouped: Vec<(&str, &PlaneGroup)> = slots
        .iter()
        .filter_map(|slot| Some((slot.name.as_str(), slot.facts.group.as_ref()?)))
        .collect();
    for (at, (plane, group)) in grouped.iter().enumerate() {
        if group.parameter.is_empty() {
            return Err(bad(format!("slot {plane:?} group names no parameter")));
        }
        if group.field.is_empty() {
            return Err(bad(format!("slot {plane:?} group names no field")));
        }
        for (other, held) in &grouped[..at] {
            if held.parameter != group.parameter {
                continue;
            }
            if held.form != group.form {
                return Err(bad(format!(
                    "the parameter {:?} is stated as both {} and {}",
                    group.parameter, held.form, group.form
                )));
            }
            if held.field == group.field && other != plane {
                return Err(bad(format!(
                    "the field {:?} of parameter {:?} is stated twice, by {other:?} and {plane:?}",
                    group.field, group.parameter
                )));
            }
        }
    }
    Ok(())
}

/// The members of an object under `key` whose names are free, each stated once.
fn members_any<'a>(json: &'a Json, key: &str) -> Result<&'a [(String, Json)], Refusal> {
    let Json::Obj(items) = json else {
        return Err(wrong(key, "not an object"));
    };
    for (at, (name, _)) in items.iter().enumerate() {
        if items[..at].iter().any(|(seen, _)| seen == name) {
            return Err(wrong(key, &format!("the member {name:?} is stated twice")));
        }
    }
    Ok(items)
}

/// The derivative a kernel is.
pub(super) fn derivative_read(json: &Json) -> Result<DerivativeTag, Refusal> {
    let items = members(
        json,
        "derivative",
        &[
            "kind",
            "wrt",
            "primal",
            "primal_unit",
            "jump",
            "steps_reverse",
        ],
        &["kind", "wrt", "primal"],
    )?;
    let kind = text_of(
        member(items, "kind").unwrap_or(&Json::Null),
        "derivative kind",
    )?;
    if !DERIVATIVE_KINDS.contains(&kind.as_str()) {
        return Err(wrong(
            "derivative",
            &format!("the kind {kind:?} is not one of {DERIVATIVE_KINDS:?}"),
        ));
    }
    let primal_unit = match member(items, "primal_unit") {
        None | Some(Json::Null) => None,
        Some(unit) => {
            let digest = text_of(unit, "primal_unit")?;
            if !is_digest(&digest) {
                return Err(wrong("primal_unit", "not 64 hex digits"));
            }
            Some(digest)
        }
    };
    Ok(DerivativeTag {
        kind,
        wrt: list_of(member(items, "wrt").unwrap_or(&Json::Null), "wrt", |n| {
            text_of(n, "wrt")
        })?,
        primal: text_of(member(items, "primal").unwrap_or(&Json::Null), "primal")?,
        primal_unit,
        jump: member(items, "jump")
            .map(|record| members_any(record, "derivative jump").map(|_| record.clone()))
            .transpose()?,
        steps_reverse: member(items, "steps_reverse")
            .map(|record| members_any(record, "derivative steps_reverse").map(|_| record.clone()))
            .transpose()?,
    })
}

/// The lanes of a fused entry.
pub(super) fn lanes_read(json: &Json) -> Result<Vec<FusedLane>, Refusal> {
    list_of(json, "lanes", |lane| {
        let items = members(
            lane,
            "lanes",
            &["name", "slots", "digest"],
            &["name", "slots", "digest"],
        )?;
        let digest = text_of(
            member(items, "digest").unwrap_or(&Json::Null),
            "lane digest",
        )?;
        if !is_digest(&digest) {
            return Err(wrong("lanes", "a digest is not 64 hex digits"));
        }
        let slots = list_of(
            member(items, "slots").unwrap_or(&Json::Null),
            "lane slots",
            |pair| match list_of(pair, "lane slot", |part| text_of(part, "lane slot"))?.as_slice() {
                [role, name] => Ok((role.clone(), name.clone())),
                _ => Err(wrong("lanes", "a slot is not a role and a name")),
            },
        )?;
        Ok(FusedLane {
            name: text_of(member(items, "name").unwrap_or(&Json::Null), "lane name")?,
            slots,
            digest,
        })
    })
}

/// The build members of a request.
pub(super) fn build_read(json: &Json) -> Result<BuildAsk, Refusal> {
    let items = members(json, "build", &["defines", "opt_level", "block"], &[])?;
    let defines = match member(items, "defines") {
        Some(list) => list_of(list, "defines", |d| {
            let define = text_of(d, "defines")?;
            refuse_address_width(&define)?;
            Ok(define)
        })?,
        None => vec![],
    };
    let opt_level = match member(items, "opt_level") {
        Some(level) => text_of(level, "opt_level")?,
        None => String::new(),
    };
    let block = match member(items, "block") {
        None | Some(Json::Null) => None,
        Some(threads) => match threads.int() {
            Some(n) if n >= 1 => Some(n),
            _ => return Err(wrong("block", "not a whole number of threads, at least 1")),
        },
    };
    Ok(BuildAsk {
        defines,
        opt_level,
        block,
    })
}

impl DerivativeTag {
    /// The tag as the request states it.
    pub(super) fn write(&self) -> Json {
        let mut o = vec![
            ("kind".to_string(), Json::Str(self.kind.clone())),
            ("wrt".into(), texts(&self.wrt)),
            ("primal".into(), Json::Str(self.primal.clone())),
        ];
        if let Some(unit) = &self.primal_unit {
            o.push(("primal_unit".into(), Json::Str(unit.clone())));
        }
        if let Some(record) = &self.jump {
            o.push(("jump".into(), record.clone()));
        }
        if let Some(record) = &self.steps_reverse {
            o.push(("steps_reverse".into(), record.clone()));
        }
        Json::Obj(o)
    }
}

impl FusedLane {
    /// The lane as the request states it.
    pub(super) fn write(&self) -> Json {
        let slots = self
            .slots
            .iter()
            .map(|(role, name)| Json::Arr(vec![Json::Str(role.clone()), Json::Str(name.clone())]))
            .collect();
        Json::Obj(vec![
            ("name".into(), Json::Str(self.name.clone())),
            ("slots".into(), Json::Arr(slots)),
            ("digest".into(), Json::Str(self.digest.clone())),
        ])
    }
}

impl BuildAsk {
    /// The build members as the request states them, none when all are at their defaults.
    pub(super) fn write(&self) -> Option<Json> {
        if *self == BuildAsk::default() {
            return None;
        }
        let mut o = vec![("defines".to_string(), texts(&self.defines))];
        if !self.opt_level.is_empty() {
            o.push(("opt_level".into(), Json::Str(self.opt_level.clone())));
        }
        if let Some(block) = self.block {
            o.push(("block".into(), Json::Num(block.to_string())));
        }
        Some(Json::Obj(o))
    }
}
